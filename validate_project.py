"""Run a small, repeatable pre-delivery validation for the prototype."""

from __future__ import annotations

import logging
import py_compile
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from generate_sample_data import generate_sample_data
from main import (
    DetectionParams,
    load_danmaku_data,
    run_detection,
    save_highlight_results,
)
from session_history import load_monitoring_session, save_monitoring_session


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


def validate_persistence(detection_result: dict) -> None:
    with TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory)
        result_files = save_highlight_results(detection_result, root / "results")
        require(result_files, "Save Results created no files")
        require((root / "results" / "params.json").is_file(), "params.json missing")
        report_ok("Save Results works")

        session_path = save_monitoring_session(
            detection_result,
            "Validation Session",
            root / "sessions",
        )
        loaded = load_monitoring_session(session_path)
        require(not loaded["curve"].empty, "History comment curve is empty")
        require(loaded["meta"]["highlight_count"] >= 1, "History lost highlights")
        report_ok("History save and load works")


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
    report_ok("Sample CSV mode executes in Streamlit test runtime")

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
    report_ok("Demo Mode loads with all controls")

    select_source("YouTube Live Chat API")
    report_ok("YouTube mode is safe without an API key")


def main() -> None:
    validate_required_files()
    validate_directories()
    data = validate_sample_data()
    detection_result = validate_detection(data)
    validate_persistence(detection_result)
    validate_app()
    report_ok("validation completed")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[FAIL] {error}")
        raise SystemExit(1) from error
