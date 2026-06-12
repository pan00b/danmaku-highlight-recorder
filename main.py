"""Multi-room danmaku highlight detection shared by the CLI and Streamlit UI."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import BinaryIO, TextIO

import pandas as pd

from connectors.csv_connector import load_from_csv


PROJECT_DIR = Path(__file__).parent
SAMPLE_FILE = PROJECT_DIR / "sample_danmaku.csv"
RESULTS_DIR = PROJECT_DIR / "results"
SESSIONS_DIR = PROJECT_DIR / "data" / "sessions"


@dataclass
class DetectionParams:
    """User-adjustable settings shared by the CLI and Streamlit UI."""

    detection_mode: str = "synchronized_event"
    data_source: str = "Sample CSV"
    connector_config_summary: dict | None = None
    chunk_duration_seconds: int = 10
    warmup_chunks: int = 6
    threshold_calculation_mode: str = "rolling"
    rolling_window_minutes: float = 5.0
    rolling_window_chunks: int | None = None
    pre_highlight_seconds: int = 20
    post_highlight_seconds: int = 20
    threshold_mode: str = "auto_mean_std"
    std_multiplier: float = 2.0
    manual_threshold: float = 100.0
    min_active_rooms: int = 2
    selected_rooms: list[str] | None = None
    room_display_names: dict[str, str] | None = None
    room_video_ids: dict[str, str] | None = None
    room_live_titles: dict[str, str] | None = None
    demo_current_chunk: int | None = None
    demo_total_chunks: int | None = None


def load_danmaku_data(csv_source: Path | str | BinaryIO | TextIO) -> pd.DataFrame:
    """Backward-compatible CSV loading entry point used by the CLI."""
    return load_from_csv(csv_source)


def calculate_threshold(
    data: pd.DataFrame,
    std_multiplier: float = 2.0,
    value_column: str | None = None,
) -> float:
    """Calculate mean + multiplier * population standard deviation."""
    if value_column is None:
        value_column = (
            "total_comment_count"
            if "total_comment_count" in data.columns
            else "comment_count"
        )

    values = data[value_column]
    return float(values.mean() + std_multiplier * values.std(ddof=0))


def calculate_rolling_threshold_series(
    values: pd.Series,
    window_chunks: int,
    std_multiplier: float,
) -> tuple[pd.Series, pd.Series]:
    """Calculate causal thresholds using only chunks before the current row."""
    if window_chunks <= 0:
        raise ValueError("rolling_window_chunks must be greater than zero.")

    history = values.astype(float).shift(1)
    rolling = history.rolling(window=window_chunks, min_periods=1)
    rolling_mean = rolling.mean()
    rolling_std = rolling.std(ddof=0).fillna(0.0)
    thresholds = rolling_mean + std_multiplier * rolling_std
    return thresholds, rolling_mean


def build_multi_room_timeline(
    data: pd.DataFrame,
    selected_rooms: list[str],
    std_multiplier: float,
    threshold_calculation_mode: str = "global",
    rolling_window_chunks: int = 30,
    warmup_chunks: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate selected rooms and mark per-room comment spikes."""
    if not selected_rooms:
        raise ValueError("Select at least one room for detection.")

    filtered = data[data["room_id"].isin(selected_rooms)].copy()
    missing_rooms = sorted(set(selected_rooms) - set(filtered["room_id"]))
    if missing_rooms:
        raise ValueError(f"Rooms not found in CSV: {', '.join(missing_rooms)}")

    # Every selected room should have one row for every chunk in this prototype.
    room_counts = filtered.pivot(
        index="chunk_id", columns="room_id", values="comment_count"
    ).sort_index()
    room_counts = room_counts.reindex(columns=selected_rooms)
    if room_counts.isna().any().any():
        raise ValueError("Some selected rooms are missing data for one or more chunks.")

    times = (
        filtered.groupby("chunk_id", as_index=True)[["start_time", "end_time"]]
        .first()
        .sort_index()
    )
    timeline = times.join(room_counts)
    timeline["total_comment_count"] = room_counts.sum(axis=1)
    timeline["timeline_position"] = range(len(timeline))
    timeline["is_warmup"] = timeline["timeline_position"] < warmup_chunks

    spike_columns = []
    room_stats_rows = []
    for room in selected_rooms:
        threshold_column = f"{room}_threshold"
        mean_column = f"{room}_rolling_mean"
        if threshold_calculation_mode == "rolling":
            thresholds, rolling_mean = calculate_rolling_threshold_series(
                timeline[room], rolling_window_chunks, std_multiplier
            )
            timeline[threshold_column] = thresholds
            timeline[mean_column] = rolling_mean
        elif threshold_calculation_mode == "global":
            room_mean = float(timeline[room].mean())
            room_std = float(timeline[room].std(ddof=0))
            timeline[threshold_column] = room_mean + std_multiplier * room_std
            timeline[mean_column] = room_mean
        else:
            raise ValueError(
                f"Unknown threshold_calculation_mode: {threshold_calculation_mode}"
            )

        spike_column = f"{room}_is_spike"
        timeline[spike_column] = (
            (~timeline["is_warmup"])
            & timeline[threshold_column].notna()
            & (timeline[room] > timeline[threshold_column])
        )
        spike_columns.append(spike_column)
        latest_threshold = timeline[threshold_column].dropna()
        room_stats_rows.append(
            {
                "room_id": room,
                "room_mean": float(timeline[room].mean()),
                "room_std": float(timeline[room].std(ddof=0)),
                "room_spike_threshold": (
                    float(latest_threshold.iloc[-1])
                    if not latest_threshold.empty
                    else None
                ),
            }
        )

    timeline["active_room_count"] = timeline[spike_columns].sum(axis=1).astype(int)
    return timeline.reset_index(), pd.DataFrame(room_stats_rows)


def _detect_timeline_highlights(
    timeline: pd.DataFrame,
    trigger_column: str,
    value_column: str,
    threshold_column: str,
    detection_mode: str,
    room_id: str,
    detected_reason: str,
    chunk_duration_seconds: int = 10,
    pre_highlight_seconds: int = 20,
    post_highlight_seconds: int = 20,
) -> list[dict]:
    """Run the shared ring-buffer state machine for one ordered timeline."""
    if chunk_duration_seconds <= 0:
        raise ValueError("chunk_duration_seconds must be greater than zero.")

    pre_buffer_chunks = math.ceil(pre_highlight_seconds / chunk_duration_seconds)
    cooldown_chunks = math.ceil(post_highlight_seconds / chunk_duration_seconds)
    ring_buffer: deque[dict] = deque(maxlen=pre_buffer_chunks)

    state = "NORMAL"
    current_chunks: list[dict] = []
    highlights: list[dict] = []
    cooldown_chunks_saved = 0

    def finish_highlight() -> None:
        nonlocal current_chunks
        if not current_chunks:
            return

        completed_chunks = current_chunks.copy()

        # Nearby spikes can produce overlapping pre/post windows. Treat those
        # windows as one continuous highlight instead of saving duplicates.
        if highlights and completed_chunks[0]["chunk_id"] <= highlights[-1]["end_chunk"]:
            chunks_by_id = {
                int(chunk["chunk_id"]): chunk
                for chunk in highlights[-1]["chunks"] + completed_chunks
            }
            completed_chunks = [chunks_by_id[key] for key in sorted(chunks_by_id)]
            highlights.pop()

        peak = max(completed_chunks, key=lambda item: item[value_column])
        highlight_number = len(highlights) + 1
        highlight = {
            "detection_mode": detection_mode,
            "room_id": room_id,
            "highlight_id": f"highlight_{highlight_number:03d}",
            "detected_reason": detected_reason,
            "start_chunk": int(completed_chunks[0]["chunk_id"]),
            "end_chunk": int(completed_chunks[-1]["chunk_id"]),
            "start_time": completed_chunks[0]["start_time"],
            "end_time": completed_chunks[-1]["end_time"],
            "included_chunks": [
                int(chunk["chunk_id"]) for chunk in completed_chunks
            ],
            "peak_chunk": int(peak["chunk_id"]),
            "max_comment_count": int(peak[value_column]),
            "threshold_at_peak": (
                float(peak[threshold_column])
                if pd.notna(peak.get(threshold_column))
                else None
            ),
            "chunks": completed_chunks,
        }
        if detection_mode == "synchronized_event":
            highlight["max_total_comment_count"] = int(peak[value_column])
            highlight["peak_active_room_count"] = int(peak["active_room_count"])
            highlight["active_room_count"] = int(peak["active_room_count"])
        highlights.append(highlight)
        current_chunks = []

    for chunk in timeline.to_dict(orient="records"):
        triggered = bool(chunk[trigger_column])

        if state == "NORMAL":
            if triggered:
                current_chunks = list(ring_buffer) + [chunk]
                state = "RECORDING"
            else:
                ring_buffer.append(chunk)

        elif state == "RECORDING":
            if triggered:
                current_chunks.append(chunk)
            elif cooldown_chunks == 0:
                finish_highlight()
                ring_buffer.clear()
                ring_buffer.append(chunk)
                state = "NORMAL"
            else:
                current_chunks.append(chunk)
                cooldown_chunks_saved = 1
                state = "COOLDOWN"

        elif state == "COOLDOWN":
            current_chunks.append(chunk)
            if triggered:
                cooldown_chunks_saved = 0
                state = "RECORDING"
            else:
                cooldown_chunks_saved += 1
                if cooldown_chunks_saved >= cooldown_chunks:
                    buffer_tail = (
                        current_chunks[-pre_buffer_chunks:]
                        if pre_buffer_chunks > 0
                        else []
                    )
                    finish_highlight()
                    ring_buffer.clear()
                    ring_buffer.extend(buffer_tail)
                    state = "NORMAL"
                    cooldown_chunks_saved = 0

    if current_chunks:
        finish_highlight()

    return highlights


def detect_synchronized_highlights(
    timeline: pd.DataFrame,
    threshold_column: str = "total_threshold",
    chunk_duration_seconds: int = 10,
    pre_highlight_seconds: int = 20,
    post_highlight_seconds: int = 20,
    min_active_rooms: int = 2,
) -> list[dict]:
    """Detect events where multiple rooms spike during the same chunk."""
    synchronized_timeline = timeline.copy()
    synchronized_timeline["is_highlight_trigger"] = (
        (~synchronized_timeline["is_warmup"])
        & synchronized_timeline[threshold_column].notna()
        & (synchronized_timeline["total_comment_count"] > synchronized_timeline[threshold_column])
        & (synchronized_timeline["active_room_count"] >= min_active_rooms)
    )
    return _detect_timeline_highlights(
        timeline=synchronized_timeline,
        trigger_column="is_highlight_trigger",
        value_column="total_comment_count",
        threshold_column=threshold_column,
        detection_mode="synchronized_event",
        room_id="multiple_rooms",
        detected_reason="Multiple rooms showed synchronized comment spikes.",
        chunk_duration_seconds=chunk_duration_seconds,
        pre_highlight_seconds=pre_highlight_seconds,
        post_highlight_seconds=post_highlight_seconds,
    )


def detect_independent_room_highlights(
    timeline: pd.DataFrame,
    selected_rooms: list[str],
    chunk_duration_seconds: int = 10,
    pre_highlight_seconds: int = 20,
    post_highlight_seconds: int = 20,
) -> list[dict]:
    """Detect each room independently with its own threshold and state machine."""
    highlights: list[dict] = []

    for room in selected_rooms:
        room_timeline = timeline[
            [
                "chunk_id",
                "start_time",
                "end_time",
                "timeline_position",
                "is_warmup",
                room,
                f"{room}_threshold",
                f"{room}_rolling_mean",
                f"{room}_is_spike",
            ]
        ].copy()
        room_timeline = room_timeline.rename(columns={room: "comment_count"})
        room_timeline["is_highlight_trigger"] = room_timeline[f"{room}_is_spike"]
        room_highlights = _detect_timeline_highlights(
            timeline=room_timeline,
            trigger_column="is_highlight_trigger",
            value_column="comment_count",
            threshold_column=f"{room}_threshold",
            detection_mode="independent_room",
            room_id=room,
            detected_reason="This room showed an individual comment spike.",
            chunk_duration_seconds=chunk_duration_seconds,
            pre_highlight_seconds=pre_highlight_seconds,
            post_highlight_seconds=post_highlight_seconds,
        )
        highlights.extend(room_highlights)

    highlights.sort(key=lambda item: (item["start_chunk"], item["room_id"]))
    for index, highlight in enumerate(highlights, start=1):
        highlight["highlight_id"] = f"highlight_{index:03d}"
    return highlights


def run_detection(data: pd.DataFrame, params: DetectionParams) -> dict:
    """Run the selected detection mode and return UI-friendly results."""
    available_rooms = sorted(data["room_id"].unique().tolist())
    selected_rooms = params.selected_rooms or available_rooms
    if params.chunk_duration_seconds <= 0:
        raise ValueError("chunk_duration_seconds must be greater than zero.")
    rolling_window_chunks = params.rolling_window_chunks or math.ceil(
        params.rolling_window_minutes * 60 / params.chunk_duration_seconds
    )
    rolling_window_chunks = max(1, int(rolling_window_chunks))
    if (
        params.detection_mode == "synchronized_event"
        and params.min_active_rooms > len(selected_rooms)
    ):
        raise ValueError("min_active_rooms cannot exceed the selected room count.")

    timeline, room_stats = build_multi_room_timeline(
        data,
        selected_rooms,
        params.std_multiplier,
        params.threshold_calculation_mode,
        rolling_window_chunks,
        params.warmup_chunks,
    )
    global_threshold = None
    room_thresholds = {
        row["room_id"]: (
            float(row["room_spike_threshold"])
            if pd.notna(row["room_spike_threshold"])
            else None
        )
        for row in room_stats.to_dict(orient="records")
    }

    if params.detection_mode == "synchronized_event":
        if params.threshold_calculation_mode == "rolling":
            thresholds, rolling_mean = calculate_rolling_threshold_series(
                timeline["total_comment_count"],
                rolling_window_chunks,
                params.std_multiplier,
            )
            timeline["total_threshold"] = thresholds
            timeline["total_rolling_mean"] = rolling_mean
            available_thresholds = thresholds.dropna()
            global_threshold = (
                float(available_thresholds.iloc[-1])
                if not available_thresholds.empty
                else None
            )
        elif params.threshold_mode == "auto_mean_std":
            global_threshold = calculate_threshold(
                timeline, params.std_multiplier, "total_comment_count"
            )
            timeline["total_threshold"] = global_threshold
            timeline["total_rolling_mean"] = float(
                timeline["total_comment_count"].mean()
            )
        elif params.threshold_mode == "manual_total_count":
            global_threshold = float(params.manual_threshold)
            timeline["total_threshold"] = global_threshold
            timeline["total_rolling_mean"] = float(
                timeline["total_comment_count"].mean()
            )
        else:
            raise ValueError(f"Unknown threshold_mode: {params.threshold_mode}")

        timeline["is_highlight_trigger"] = (
            (~timeline["is_warmup"])
            & timeline["total_threshold"].notna()
            & (timeline["total_comment_count"] > timeline["total_threshold"])
            & (timeline["active_room_count"] >= params.min_active_rooms)
        )
        highlights = detect_synchronized_highlights(
            timeline=timeline,
            threshold_column="total_threshold",
            chunk_duration_seconds=params.chunk_duration_seconds,
            pre_highlight_seconds=params.pre_highlight_seconds,
            post_highlight_seconds=params.post_highlight_seconds,
            min_active_rooms=params.min_active_rooms,
        )
    elif params.detection_mode == "independent_room":
        highlights = detect_independent_room_highlights(
            timeline=timeline,
            selected_rooms=selected_rooms,
            chunk_duration_seconds=params.chunk_duration_seconds,
            pre_highlight_seconds=params.pre_highlight_seconds,
            post_highlight_seconds=params.post_highlight_seconds,
        )
        timeline["is_highlight_trigger"] = timeline[
            [f"{room}_is_spike" for room in selected_rooms]
        ].any(axis=1)
    else:
        raise ValueError(f"Unknown detection_mode: {params.detection_mode}")

    normalized_params = asdict(params)
    normalized_params["selected_rooms"] = selected_rooms
    normalized_params["rolling_window_chunks"] = rolling_window_chunks
    normalized_params["connector_config_summary"] = (
        params.connector_config_summary or {}
    )
    room_statuses = []
    if not timeline.empty:
        latest = timeline.iloc[-1]
        for room in selected_rooms:
            threshold = latest.get(f"{room}_threshold")
            current_count = int(latest[room])
            if bool(latest.get("is_warmup", False)) or pd.isna(threshold):
                status = "WARMUP"
            elif current_count >= float(threshold):
                status = "RED"
            elif current_count >= float(threshold) * 0.8:
                status = "YELLOW"
            else:
                status = "GREEN"
            is_recording = any(
                highlight["room_id"] in {room, "multiple_rooms"}
                and highlight["start_chunk"] <= int(latest["chunk_id"])
                <= highlight["end_chunk"]
                for highlight in highlights
            )
            room_statuses.append(
                {
                    "room_id": room,
                    "current_comment_count": current_count,
                    "current_threshold": (
                        float(threshold) if pd.notna(threshold) else None
                    ),
                    "status": status,
                    "current_chunk_id": int(latest["chunk_id"]),
                    "is_recording": is_recording,
                    "rolling_mean": (
                        float(latest[f"{room}_rolling_mean"])
                        if pd.notna(latest[f"{room}_rolling_mean"])
                        else None
                    ),
                }
            )

    return {
        "params": normalized_params,
        "global_threshold": global_threshold,
        "room_thresholds": room_thresholds,
        "timeline": timeline,
        "room_stats": room_stats,
        "highlights": highlights,
        "room_statuses": room_statuses,
    }


def save_highlight_results(
    detection_result: dict,
    results_dir: Path = RESULTS_DIR,
) -> list[Path]:
    """Save summary CSV, parameter JSON and one detailed text file per highlight."""
    results_dir.mkdir(parents=True, exist_ok=True)
    for old_result in results_dir.glob("highlight_*.txt"):
        old_result.unlink()

    highlights = detection_result["highlights"]
    selected_rooms = detection_result["params"]["selected_rooms"]
    saved_files: list[Path] = []
    summary_rows = []

    for highlight in highlights:
        chunks = highlight["chunks"]
        room_display_names = detection_result["params"].get(
            "room_display_names", {}
        ) or {}
        display_name = (
            "Multiple rooms"
            if highlight["room_id"] == "multiple_rooms"
            else room_display_names.get(highlight["room_id"], highlight["room_id"])
        )
        summary_rows.append(
            {
                "detection_mode": highlight["detection_mode"],
                "room_id": highlight["room_id"],
                "display_name": display_name,
                "threshold_calculation_mode": detection_result["params"][
                    "threshold_calculation_mode"
                ],
                "warmup_chunks": detection_result["params"]["warmup_chunks"],
                "rolling_window_minutes": detection_result["params"][
                    "rolling_window_minutes"
                ],
                "highlight_id": highlight["highlight_id"],
                "start_chunk": highlight["start_chunk"],
                "end_chunk": highlight["end_chunk"],
                "start_time": highlight["start_time"],
                "end_time": highlight["end_time"],
                "peak_chunk": highlight["peak_chunk"],
                "max_comment_count": highlight["max_comment_count"],
                "threshold_at_peak": highlight["threshold_at_peak"],
                "detected_reason": highlight["detected_reason"],
            }
        )

        content = [
            f"detection mode: {highlight['detection_mode']}",
            f"room id: {highlight['room_id']}",
            f"display name: {display_name}",
            f"highlight id: {highlight['highlight_id']}",
            f"detected reason: {highlight['detected_reason']}",
            f"start chunk: {highlight['start_chunk']}",
            f"end chunk: {highlight['end_chunk']}",
            f"start time: {highlight['start_time']}",
            f"end time: {highlight['end_time']}",
            f"included chunks: {highlight['included_chunks']}",
            f"threshold at peak: {highlight['threshold_at_peak']}",
        ]
        if highlight["detection_mode"] == "synchronized_event":
            content.extend(
                [
                    "comment_count list: "
                    + str([int(chunk["total_comment_count"]) for chunk in chunks]),
                    "total_comment_count list: "
                    + str([int(chunk["total_comment_count"]) for chunk in chunks]),
                    "active_room_count list: "
                    + str([int(chunk["active_room_count"]) for chunk in chunks]),
                ]
            )
            rooms_for_file = selected_rooms
        else:
            content.append(
                "comment_count list: "
                + str([int(chunk["comment_count"]) for chunk in chunks])
            )
            rooms_for_file = []

        for room in rooms_for_file:
            content.append(
                f"{room} comment_count list: "
                + str([int(chunk[room]) for chunk in chunks])
            )

        output_path = results_dir / f"{highlight['highlight_id']}.txt"
        output_path.write_text("\n".join(content) + "\n", encoding="utf-8")
        saved_files.append(output_path)

    summary_columns = [
        "detection_mode",
        "room_id",
        "display_name",
        "threshold_calculation_mode",
        "warmup_chunks",
        "rolling_window_minutes",
        "highlight_id",
        "start_chunk",
        "end_chunk",
        "start_time",
        "end_time",
        "peak_chunk",
        "max_comment_count",
        "threshold_at_peak",
        "detected_reason",
    ]
    summary_path = results_dir / "highlight_summary.csv"
    pd.DataFrame(summary_rows, columns=summary_columns).to_csv(
        summary_path, index=False
    )
    saved_files.append(summary_path)

    params_path = results_dir / "params.json"
    params_path.write_text(
        json.dumps(detection_result["params"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    saved_files.append(params_path)
    return saved_files


def main() -> None:
    """Run the CLI with the same default parameters used by the UI."""
    data = load_danmaku_data(SAMPLE_FILE)
    params = DetectionParams(
        data_source="Sample CSV",
        connector_config_summary={
            "uploaded_csv_provided": False,
            "using_bundled_sample": True,
        },
        selected_rooms=sorted(data["room_id"].unique()),
    )
    result = run_detection(data, params)
    saved_files = save_highlight_results(result, RESULTS_DIR)

    print(f"Loaded rows: {len(data)}")
    print(f"Selected rooms: {', '.join(result['params']['selected_rooms'])}")
    print(f"Detection mode: {result['params']['detection_mode']}")
    if result["global_threshold"] is not None:
        print(f"Global threshold: {result['global_threshold']:.2f}")
    print(f"Highlights detected: {len(result['highlights'])}")
    for highlight in result["highlights"]:
        print(
            f"- {highlight['highlight_id']}.txt: chunks "
            f"{highlight['start_chunk']} to {highlight['end_chunk']}, "
            f"peak {highlight['peak_chunk']}"
        )
    print(f"Saved files: {len(saved_files)} in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
