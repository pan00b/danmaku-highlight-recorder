"""File-based monitoring session history for the prototype."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import pandas as pd

from main import SESSIONS_DIR, save_highlight_results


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
    detection_result["timeline"].to_csv(
        session_path / "comment_curve.csv", index=False
    )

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
        meta["session_path"] = str(session_path)
        sessions.append(meta)
    return sorted(sessions, key=lambda item: item["created_at"], reverse=True)


def load_monitoring_session(session_path: str | Path) -> dict:
    """Read metadata, summary and curve files for the History UI."""
    path = Path(session_path)
    return {
        "meta": json.loads((path / "session_meta.json").read_text(encoding="utf-8")),
        "params": json.loads((path / "params.json").read_text(encoding="utf-8")),
        "summary": pd.read_csv(path / "highlight_summary.csv"),
        "curve": pd.read_csv(path / "comment_curve.csv"),
    }
