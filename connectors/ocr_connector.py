"""Fallback OCR connector prototype."""

from __future__ import annotations

import pandas as pd

from .base_connector import empty_normalized_dataframe


def estimate_comment_count_from_screen(
    video_path_or_screenshot_dir: str,
    chunk_duration_seconds: int,
) -> pd.DataFrame:
    """Return an empty result for the intentionally unimplemented OCR fallback.

    A future version may estimate visible comment counts from screenshots, but
    scrolling, overlap, transparency and font variation make OCR less reliable
    than official message APIs. This prototype adds no OCR dependencies.
    """
    if chunk_duration_seconds <= 0:
        raise ValueError("chunk_duration_seconds must be greater than zero.")
    if not video_path_or_screenshot_dir:
        message = "Provide a screenshot directory or video path for a future OCR prototype."
    else:
        message = "OCR connector scaffold only; no files were processed."
    return empty_normalized_dataframe(message)

