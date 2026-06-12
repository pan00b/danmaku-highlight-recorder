"""File-based monitoring session history for the prototype."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import pandas as pd

from main import SESSIONS_DIR, save_highlight_results


COMMENT_CURVE_COLUMNS = [
    "room_id",
    "display_name",
    "video_id",
    "monitor_chunk_id",
    "chunk_start_wall_time_utc",
    "chunk_start_wall_time_jst",
    "live_time",
    "monitor_time",
    "comment_count",
    "threshold",
    "status",
]


def _to_jst(value: object) -> str | None:
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return None
    return timestamp.tz_convert("Asia/Tokyo").strftime("%Y-%m-%d %H:%M:%S JST")


def build_session_comment_curve(detection_result: dict) -> pd.DataFrame:
    """Normalize wide detection timelines into a durable per-room history curve."""
    timeline = detection_result["timeline"]
    params = detection_result["params"]
    rooms = params.get("selected_rooms", [])
    display_names = params.get("room_display_names", {}) or {}
    video_ids = params.get("room_video_ids", {}) or {}
    highlights = detection_result.get("highlights", [])
    rows = []

    for _, chunk in timeline.iterrows():
        monitor_chunk = int(chunk.get("monitor_chunk_id", chunk["chunk_id"]))
        for room in rooms:
            threshold = chunk.get(f"{room}_threshold")
            valid_threshold = bool(pd.notna(threshold) and float(threshold) > 0)
            is_warmup = bool(chunk.get("is_warmup", False)) or not valid_threshold
            recording = any(
                highlight["room_id"] in {room, "multiple_rooms"}
                and highlight["start_chunk"] <= int(chunk["chunk_id"])
                <= highlight["end_chunk"]
                for highlight in highlights
            )
            current_count = int(chunk[room])
            if is_warmup:
                status = "Learning"
            elif recording:
                status = "Recording"
            elif current_count >= float(threshold):
                status = "Spike"
            elif current_count >= float(threshold) * 0.8:
                status = "Near threshold"
            else:
                status = "Normal"

            start_value = chunk.get("start_time")
            start_timestamp = pd.to_datetime(start_value, utc=True, errors="coerce")
            rows.append(
                {
                    "room_id": room,
                    "display_name": display_names.get(room, room),
                    "video_id": video_ids.get(room),
                    "monitor_chunk_id": monitor_chunk,
                    "chunk_start_wall_time_utc": (
                        start_timestamp.isoformat()
                        if pd.notna(start_timestamp)
                        else None
                    ),
                    "chunk_start_wall_time_jst": (
                        chunk.get("wall_time_jst") or _to_jst(start_value)
                    ),
                    "live_time": chunk.get("live_time_formatted", "unavailable"),
                    "monitor_time": chunk.get(
                        "monitor_time_formatted", "unavailable"
                    ),
                    "comment_count": current_count,
                    "threshold": float(threshold) if valid_threshold else None,
                    "status": status,
                }
            )
    return pd.DataFrame(rows, columns=COMMENT_CURVE_COLUMNS)


def save_monitoring_session(
    detection_result: dict,
    live_title: str,
    sessions_dir: Path = SESSIONS_DIR,
) -> Path:
    """Save one immutable monitoring snapshot without using a database."""
    created_at = datetime.now().astimezone()
    session_id = f"session_{created_at:%Y%m%d_%H%M%S}"
    session_path = sessions_dir / session_id
    suffix = 1
    while session_path.exists():
        session_path = sessions_dir / f"{session_id}_{suffix:02d}"
        suffix += 1
    session_path.mkdir(parents=True, exist_ok=False)

    save_highlight_results(detection_result, session_path)
    comment_curve = build_session_comment_curve(detection_result)
    comment_curve.to_csv(session_path / "comment_curve.csv", index=False)

    params = detection_result["params"]
    connector_summary = params.get("connector_config_summary", {})
    meta = {
        "session_id": session_path.name,
        "created_at": created_at.isoformat(),
        "live_title": live_title or "Untitled monitoring session",
        "data_source": params["data_source"],
        "detection_mode": params["detection_mode"],
        "selected_rooms": params["selected_rooms"],
        "highlight_count": len(detection_result["highlights"]),
        "chunk_duration_seconds": params["chunk_duration_seconds"],
        "warmup_chunks": params["warmup_chunks"],
        "threshold_calculation_mode": params["threshold_calculation_mode"],
        "rolling_window_minutes": params["rolling_window_minutes"],
        "live_titles": connector_summary.get("live_titles", []),
        "video_ids": connector_summary.get("video_ids", []),
        "room_ids": connector_summary.get(
            "youtube_room_ids", params["selected_rooms"]
        ),
        "room_display_names": params.get("room_display_names", {}),
        "room_video_ids": params.get("room_video_ids", {}),
        "room_live_titles": params.get("room_live_titles", {}),
        "monitor_started_at_utc": params.get("monitor_started_at_utc", {}),
        "current_wall_time_utc": params.get("current_wall_time_utc"),
        "youtube_actual_start_time_utc": params.get(
            "youtube_actual_start_time_utc", {}
        ),
        "total_rooms": len(params.get("selected_rooms", [])),
        "total_messages": int(comment_curve["comment_count"].sum()),
        "total_api_polls": int(connector_summary.get("total_api_polls", 0)),
        "demo_progress": (
            f"{int(params.get('demo_current_chunk', 0)) + 1} / "
            f"{params.get('demo_total_chunks', 0)}"
            if params.get("data_source") == "Demo Mode"
            else None
        ),
    }
    (session_path / "session_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return session_path


def list_monitoring_sessions(sessions_dir: Path = SESSIONS_DIR) -> list[dict]:
    """Load valid session metadata, newest first."""
    if not sessions_dir.exists():
        return []

    sessions = []
    for session_path in sessions_dir.glob("session_*"):
        meta_path = session_path / "session_meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        meta.setdefault("created_at", session_path.name.replace("session_", ""))
        meta.setdefault("data_source", "Unknown")
        meta.setdefault("detection_mode", "unknown")
        meta.setdefault("selected_rooms", [])
        meta.setdefault("highlight_count", 0)
        meta["session_path"] = str(session_path)
        sessions.append(meta)
    return sorted(sessions, key=lambda item: item.get("created_at", ""), reverse=True)


def load_monitoring_session(session_path: str | Path) -> dict:
    """Read metadata, summary and curve files for the History UI."""
    path = Path(session_path)

    def read_json(filename: str) -> dict:
        file_path = path / filename
        if not file_path.exists():
            return {}
        try:
            return json.loads(file_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def read_csv(filename: str) -> pd.DataFrame:
        file_path = path / filename
        if not file_path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(file_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
            return pd.DataFrame()

    return {
        "meta": read_json("session_meta.json"),
        "params": read_json("params.json"),
        "summary": read_csv("highlight_summary.csv"),
        "curve": read_csv("comment_curve.csv"),
    }
