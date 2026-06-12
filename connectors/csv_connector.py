"""Connector for bundled or uploaded sample CSV files."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, TextIO

import pandas as pd

from .base_connector import normalize_comment_dataframe


def load_from_csv(csv_source: Path | str | BinaryIO | TextIO) -> pd.DataFrame:
    """Read a path or uploaded file and return normalized comment chunks."""
    if isinstance(csv_source, (str, Path)) and not Path(csv_source).exists():
        raise FileNotFoundError(
            f"Sample data was not found at {csv_source}. "
            "Run 'python generate_sample_data.py' first."
        )

    return normalize_comment_dataframe(pd.read_csv(csv_source))

