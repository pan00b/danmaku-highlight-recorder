"""Run a small, repeatable pre-delivery validation for the prototype."""

from __future__ import annotations

import logging
import json
import py_compile
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from generate_sample_data import generate_sample_data
from connectors.youtube_connector import (
    ensure_room_chunks_up_to_now,
    get_youtube_video_metadata,
    room_state_to_chunk_dataframe,
    should_poll_youtube_room,
)
from main import (
    DetectionParams,
    load_danmaku_data,
    run_detection,
    save_highlight_results,
)
from session_history import (
    list_monitoring_sessions,
    load_monitoring_session,
    save_monitoring_session,
)


PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_FILE = PROJECT_DIR / "sample_danmaku.csv"
RESULTS_DIR = PROJECT_DIR / "results"
SESSIONS_DIR = PROJECT_DIR / "data" / "sessions"

REQUIRED_FILES = (
    "README.md",
    "requirements.txt",
    "app.py",
    "main.py",
    "generate_sample_data.py",
    "docs/system_design.md",
    "PROJECT_SUMMARY_JA.md",
    "GITHUB_CHECKLIST.md",
    "run_app.bat",
    "run_demo_check.bat",
    ".streamlit/config.toml",
)


def report_ok(message: str) -> None:
    print(f"[OK] {message}")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def validate_required_files() -> None:
    for relative_path in REQUIRED_FILES:
        require((PROJECT_DIR / relative_path).is_file(), f"Missing {relative_path}")
        report_ok(f"{relative_path} exists")


def validate_sample_data() -> pd.DataFrame:
    data = generate_sample_data()
    data.to_csv(SAMPLE_FILE, index=False)
    report_ok("sample data generated")

    loaded = load_danmaku_data(SAMPLE_FILE)
    required_columns = {
        "chunk_id",
        "start_time",
        "end_time",
        "room_id",
        "comment_count",
    }
    require(required_columns.issubset(loaded.columns), "Sample CSV columns are invalid")
    require(loaded["room_id"].nunique() >= 2, "Sample CSV needs multiple rooms")
    report_ok("multi-room sample data found")
    return loaded


def validate_directories() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    report_ok("results/ directory is ready")
    report_ok("data/sessions/ directory is ready")


def validate_detection(data: pd.DataFrame) -> dict:
    rooms = sorted(data["room_id"].unique().tolist())
    warmup_data = data[data["chunk_id"] < 6].copy()
    warmup_result = run_detection(
        warmup_data,
        DetectionParams(
            selected_rooms=rooms,
            warmup_chunks=6,
            threshold_calculation_mode="rolling",
        ),
    )
    require(not warmup_result["highlights"], "Warm-up triggered a highlight")
    require(
        all(status["status"] == "WARMUP" for status in warmup_result["room_statuses"]),
        "Warm-up Room Cards are not in Learning state",
    )
    require(
        all(status["current_threshold"] is None for status in warmup_result["room_statuses"]),
        "Warm-up threshold should remain unavailable",
    )
    report_ok("warm-up blocks highlights and keeps Learning state")

    ready_data = data[data["chunk_id"] <= 6].copy()
    ready_result = run_detection(
        ready_data,
        DetectionParams(
            selected_rooms=rooms,
            warmup_chunks=6,
            threshold_calculation_mode="rolling",
        ),
    )
    require(
        all(status["status"] != "WARMUP" for status in ready_result["room_statuses"]),
        "Post-warm-up status did not become ready",
    )
    report_ok("post-warm-up status can become Normal/Near threshold/Spike")

    zero_rows = []
    for chunk_id in range(7):
        for room in ("youtube_A", "youtube_B"):
            zero_rows.append(
                {
                    "chunk_id": chunk_id,
                    "start_time": f"2026-06-12T00:00:{chunk_id:02d}Z",
                    "end_time": f"2026-06-12T00:00:{chunk_id + 1:02d}Z",
                    "room_id": room,
                    "comment_count": 0,
                }
            )
    zero_result = run_detection(
        pd.DataFrame(zero_rows),
        DetectionParams(
            data_source="YouTube Live Chat API",
            selected_rooms=["youtube_A", "youtube_B"],
            warmup_chunks=6,
            threshold_calculation_mode="rolling",
            room_display_names={"youtube_A": "Room 1", "youtube_B": "Room 2"},
            room_video_ids={"youtube_A": "abcdefghijk", "youtube_B": "lmnopqrstuv"},
        ),
    )
    require(not zero_result["highlights"], "Zero threshold triggered a highlight")
    require(
        all(status["threshold"] == 1.0 for status in zero_result["room_statuses"]),
        "Zero YouTube baselines did not use the minimum threshold",
    )
    require(
        all(status["status"] == "GREEN" for status in zero_result["room_statuses"]),
        "Zero comments should be Normal after YouTube warm-up",
    )
    report_ok("zero YouTube baselines become Normal without Recording")

    result = run_detection(
        data,
        DetectionParams(
            selected_rooms=rooms,
            detection_mode="synchronized_event",
            threshold_calculation_mode="rolling",
            room_display_names={room: f"Room {index}" for index, room in enumerate(rooms, 1)},
            room_video_ids={},
        ),
    )
    require(result["timeline"].shape[0] > 0, "Detection timeline is empty")
    require(len(result["highlights"]) >= 1, "No highlight detected in sample data")
    report_ok(f"core detection works ({len(result['highlights'])} highlights)")
    required_time_fields = {
        "monitor_start_chunk",
        "monitor_end_chunk",
        "live_start_time_formatted",
        "live_end_time_formatted",
        "monitor_start_time_formatted",
        "monitor_end_time_formatted",
        "highlight_start_wall_time_jst",
        "youtube_vod_url_at_start",
    }
    require(
        required_time_fields.issubset(result["highlights"][0]),
        "Highlight time fields are incomplete",
    )
    report_ok("monitor/live time fields are available")

    independent_result = run_detection(
        data,
        DetectionParams(
            selected_rooms=rooms,
            detection_mode="independent_room",
            threshold_calculation_mode="rolling",
        ),
    )
    require(
        len(independent_result["highlights"]) >= 1,
        "Independent Room Mode detected no sample highlights",
    )
    report_ok("both detection modes work")

    # Empty selections must fail predictably or fall back safely, never crash later.
    fallback_result = run_detection(data, DetectionParams(selected_rooms=[]))
    require(fallback_result["params"]["selected_rooms"], "Empty room fallback failed")
    report_ok("empty selected_rooms is handled safely")
    return result


def validate_youtube_wall_clock_warmup() -> None:
    started_at = pd.Timestamp("2026-06-12T00:00:00Z")
    room_state = {
        "monitor_started_at_utc": started_at.isoformat(),
        "monitor_started_at": started_at.isoformat(),
        "messages": [],
        "chunk_records": [],
        "running": True,
    }

    ensure_room_chunks_up_to_now(
        room_state, started_at + pd.Timedelta(seconds=59), 10
    )
    require(
        room_state["observed_chunk_count"] == 6,
        "YouTube wall-clock chunks did not advance during warm-up",
    )
    warmup_frame = room_state_to_chunk_dataframe(
        "youtube_validation",
        room_state,
        10,
        now=started_at + pd.Timedelta(seconds=59),
    )
    warmup_result = run_detection(
        warmup_frame,
        DetectionParams(
            data_source="YouTube Live Chat API",
            detection_mode="independent_room",
            selected_rooms=["youtube_validation"],
            warmup_chunks=6,
            chunk_duration_seconds=10,
            threshold_calculation_mode="rolling",
        ),
    )
    require(
        warmup_result["room_statuses"][0]["status"] == "WARMUP",
        "YouTube warm-up ended before six full baseline chunks",
    )

    ensure_room_chunks_up_to_now(
        room_state, started_at + pd.Timedelta(seconds=60), 10
    )
    require(
        room_state["observed_chunk_count"] == 7,
        "YouTube wall-clock chunk was not created after 60 seconds",
    )
    require(
        all(record["comment_count"] == 0 for record in room_state["chunk_records"]),
        "Zero-comment YouTube chunks were not preserved",
    )
    require(
        all(
            key in room_state["chunk_records"][0]
            for key in (
                "chunk_start_wall_time_utc",
                "chunk_end_wall_time_utc",
                "chunk_start_wall_time_jst",
                "chunk_end_wall_time_jst",
            )
        ),
        "YouTube chunk wall-clock fields are incomplete",
    )
    ready_frame = room_state_to_chunk_dataframe(
        "youtube_validation",
        room_state,
        10,
        now=started_at + pd.Timedelta(seconds=60),
    )
    ready_result = run_detection(
        ready_frame,
        DetectionParams(
            data_source="YouTube Live Chat API",
            detection_mode="independent_room",
            selected_rooms=["youtube_validation"],
            warmup_chunks=6,
            chunk_duration_seconds=10,
            threshold_calculation_mode="rolling",
        ),
    )
    status = ready_result["room_statuses"][0]
    require(status["warmup_finished"], "YouTube warm-up did not finish at 60 seconds")
    require(status["current_threshold"] == 1.0, "Minimum threshold was not applied")
    require(status["status"] == "GREEN", "Zero comments should become Normal")
    require(not ready_result["highlights"], "Warm-up generated a false highlight")
    report_ok("YouTube wall-clock warm-up finishes with zero-comment chunks")


def validate_persistence(detection_result: dict) -> None:
    with TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory)
        result_files = save_highlight_results(detection_result, root / "results")
        require(result_files, "Save Results created no files")
        require((root / "results" / "params.json").is_file(), "params.json missing")
        summary = pd.read_csv(root / "results" / "highlight_summary.csv")
        readable_columns = {
            "highlight_id",
            "display_name",
            "detected_reason",
            "duration_seconds",
            "start_time_display",
            "end_time_display",
            "peak_comment_count",
            "threshold_at_peak",
            "active_room_count",
        }
        require(
            readable_columns.issubset(summary.columns),
            "Highlight summary is missing readable result columns",
        )
        highlight_text = (root / "results" / "highlight_001.txt").read_text(
            encoding="utf-8"
        )
        require(
            all(
                heading in highlight_text
                for heading in ("Time", "Peak", "Included chunks", "Per-room reaction")
            ),
            "Highlight text output is not human readable",
        )
        saved_params = json.loads(
            (root / "results" / "params.json").read_text(encoding="utf-8")
        )
        serialized_params = json.dumps(saved_params).lower()
        require(
            all(secret not in serialized_params for secret in ("api_key\"", "oauth_token", "access_key")),
            "Saved params contain a credential field",
        )
        report_ok("Save Results works")
        report_ok("highlight CSV/TXT output is presentation ready")
        report_ok("saved params contain no API credentials")

        session_path = save_monitoring_session(
            detection_result,
            "Validation Session",
            root / "sessions",
        )
        loaded = load_monitoring_session(session_path)
        require(not loaded["curve"].empty, "History comment curve is empty")
        require(loaded["meta"]["highlight_count"] >= 1, "History lost highlights")
        report_ok("History save and load works")

        youtube_data = pd.DataFrame(
            [
                {
                    "chunk_id": chunk_id,
                    "start_time": f"2026-06-12T00:00:{chunk_id:02d}Z",
                    "end_time": f"2026-06-12T00:00:{chunk_id + 1:02d}Z",
                    "room_id": room,
                    "comment_count": 0,
                }
                for chunk_id in range(3)
                for room in ("youtube_A", "youtube_B")
            ]
        )
        youtube_result = run_detection(
            youtube_data,
            DetectionParams(
                data_source="YouTube Live Chat API",
                selected_rooms=["youtube_A", "youtube_B"],
                warmup_chunks=6,
                room_display_names={"youtube_A": "Room 1", "youtube_B": "Room 2"},
                room_video_ids={
                    "youtube_A": "abcdefghijk",
                    "youtube_B": "lmnopqrstuv",
                },
                connector_config_summary={"total_api_polls": 2},
            ),
        )
        youtube_session = save_monitoring_session(
            youtube_result, "YouTube Validation", root / "sessions"
        )
        loaded_youtube = load_monitoring_session(youtube_session)
        required_curve_columns = {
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
        }
        require(
            required_curve_columns.issubset(loaded_youtube["curve"].columns),
            "YouTube history curve columns are incomplete",
        )
        require(
            loaded_youtube["meta"]["data_source"] == "YouTube Live Chat API",
            "YouTube session source was not saved",
        )
        require(
            loaded_youtube["meta"]["highlight_count"] == 0
            and loaded_youtube["summary"].empty,
            "Zero-highlight YouTube session was not preserved",
        )
        session_sources = {
            item["data_source"] for item in list_monitoring_sessions(root / "sessions")
        }
        require(
            {"Sample CSV", "YouTube Live Chat API"}.issubset(session_sources),
            "History list filtered out a supported data source",
        )
        report_ok("zero-highlight YouTube History session works")
        report_ok("History lists Sample and YouTube sessions together")

        legacy_session = root / "sessions" / "session_legacy"
        legacy_session.mkdir()
        (legacy_session / "session_meta.json").write_text(
            json.dumps({"data_source": "Sample CSV"}), encoding="utf-8"
        )
        loaded_legacy = load_monitoring_session(legacy_session)
        require(
            loaded_legacy["summary"].empty
            and loaded_legacy["curve"].empty
            and loaded_legacy["params"] == {},
            "Legacy session fallback failed",
        )
        report_ok("History tolerates legacy sessions with missing files")


def validate_app() -> None:
    # Compilation verifies imports and syntax without starting a Streamlit server.
    py_compile.compile(str(PROJECT_DIR / "app.py"), doraise=True)
    report_ok("app.py compiles without starting Streamlit")

    # Streamlit's test runner executes the page in its native runtime, still without
    # opening a web server. This catches widget/session-state integration errors.
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        report_ok("Streamlit AppTest unavailable; compile check completed")
        return

    logging.getLogger(
        "streamlit.runtime.scriptrunner_utils.script_run_context"
    ).setLevel(logging.ERROR)
    app_test = AppTest.from_file(str(PROJECT_DIR / "app.py"), default_timeout=30)
    app_test.run()
    require(not app_test.exception, f"Streamlit page error: {app_test.exception}")
    run_button = next(
        button for button in app_test.button if button.label == "Run Detection"
    )
    run_button.click().run()
    require(not app_test.exception, f"Sample detection UI error: {app_test.exception}")
    metric_labels = [metric.label for metric in app_test.metric]
    require("Live Time" in metric_labels, "Room Cards do not show Live Time")
    require("Monitor Time" in metric_labels, "Room Cards do not show Monitor Time")
    require("Chunk" not in metric_labels, "Chunk is still a primary Room Card metric")
    rendered_text = "\n".join(
        item.value for item in [*app_test.markdown, *app_test.info] if item.value
    )
    require("Highlight timeline" in rendered_text, "Highlight timeline is missing")
    require("Highlight 001" in rendered_text, "Highlight Cards are missing")
    require(
        {"Peak Comments", "Threshold / Active Rooms"}.issubset(metric_labels),
        "Highlight Card metrics are incomplete",
    )
    report_ok("Sample CSV Room Cards use Live Time and Monitor Time")
    report_ok("Highlight timeline and product cards render")

    def select_source(value: str) -> None:
        source_widget = next(
            widget for widget in app_test.selectbox if widget.label == "Data Source"
        )
        source_widget.select(value)
        app_test.run()
        require(
            not app_test.exception,
            f"{value} page error: {app_test.exception}",
        )

    select_source("Demo Mode")
    demo_buttons = {button.label for button in app_test.button}
    require(
        {"Start Demo", "Pause Demo", "Next Chunk", "Reset Demo"}.issubset(
            demo_buttons
        ),
        "Demo controls are incomplete",
    )
    start_demo = next(button for button in app_test.button if button.label == "Start Demo")
    start_demo.click().run()
    require(not app_test.exception, f"Demo start error: {app_test.exception}")
    require(
        any("Learning / Warm-up" in markdown.value for markdown in app_test.markdown),
        "Demo does not show Learning / Warm-up after start",
    )
    report_ok("Demo Mode loads with all controls")

    select_source("YouTube Live Chat API")
    report_ok("YouTube mode is safe without an API key")

    metadata = get_youtube_video_metadata("KW2RYCUEnwo", "")
    require(metadata["actual_start_time"] is None, "No-key metadata fallback failed")
    report_ok("YouTube metadata fallback is safe without an API key")

    room_state = {"running": True, "next_poll_at": 100.0}
    require(
        not should_poll_youtube_room(None, room_state, 200.0),
        "UI auto-refresh would trigger an API poll",
    )
    require(
        not should_poll_youtube_room("poll", room_state, 99.0),
        "Polling interval guard failed",
    )
    require(
        should_poll_youtube_room("poll", room_state, 100.0),
        "Explicit poll was incorrectly blocked",
    )
    report_ok("UI auto-refresh is separated from YouTube API polling")


def main() -> None:
    validate_required_files()
    validate_directories()
    data = validate_sample_data()
    detection_result = validate_detection(data)
    validate_youtube_wall_clock_warmup()
    validate_persistence(detection_result)
    validate_app()
    report_ok("validation completed")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[FAIL] {error}")
        raise SystemExit(1) from error
