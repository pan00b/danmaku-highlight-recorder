"""Future connector for the official Bilibili Live Open Platform."""

from __future__ import annotations

import pandas as pd

from .base_connector import empty_normalized_dataframe


def fetch_bilibili_live_comments(
    room_id: str,
    access_key: str,
    chunk_duration_seconds: int,
) -> pd.DataFrame:
    """Return a safe stub for a future official Bilibili integration.

    TODO: Authenticate through Bilibili Live Open Platform, receive permitted
    live-room events, aggregate comment timestamps, and normalize the result.
    No scraping, reverse engineering or restriction bypass is implemented.
    """
    if chunk_duration_seconds <= 0:
        raise ValueError("chunk_duration_seconds must be greater than zero.")
    if not room_id or not access_key:
        message = "Bilibili room ID and access key are required for a future connector."
    else:
        message = "Bilibili connector scaffold only; no platform request was sent."
    return empty_normalized_dataframe(message)

