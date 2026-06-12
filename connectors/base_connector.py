"""Shared contract for all comment data source connectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


NORMALIZED_COLUMNS = [
    "chunk_id",
    "start_time",
    "end_time",
    "room_id",
    "comment_count",
]


def empty_normalized_dataframe(message: str = "") -> pd.DataFrame:
    """Return an empty connector result with the required output columns."""
    data = pd.DataFrame(columns=NORMALIZED_COLUMNS)
    data.attrs["connector_message"] = message
    return data


def normalize_comment_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize connector output for the detection module.

    Detection code only depends on this DataFrame format, so it does not need
    to know whether comments came from CSV, YouTube, Twitch, Bilibili or OCR.
    """
    missing_columns = set(NORMALIZED_COLUMNS) - set(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Connector data is missing required columns: {missing}")

    normalized = data[NORMALIZED_COLUMNS].copy()
    normalized["chunk_id"] = pd.to_numeric(
        normalized["chunk_id"], errors="raise"
    ).astype(int)
    normalized["comment_count"] = pd.to_numeric(
        normalized["comment_count"], errors="raise"
    ).astype(int)
    normalized["room_id"] = normalized["room_id"].astype(str)

    if (normalized["comment_count"] < 0).any():
        raise ValueError("comment_count cannot be negative.")
    if normalized.duplicated(subset=["chunk_id", "room_id"]).any():
        raise ValueError("Each chunk_id and room_id pair must appear only once.")

    return normalized.sort_values(["chunk_id", "room_id"]).reset_index(drop=True)


class BaseConnector(ABC):
    """Optional object-oriented contract for future live connectors."""

    @abstractmethod
    def fetch(self, **config: Any) -> pd.DataFrame:
        """Return comments in NORMALIZED_COLUMNS format."""

