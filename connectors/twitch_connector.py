"""Future connector for Twitch's officially supported chat interfaces."""

from __future__ import annotations

import pandas as pd

from .base_connector import empty_normalized_dataframe


def fetch_twitch_chat(
    channel_name: str,
    oauth_token: str,
    chunk_duration_seconds: int,
) -> pd.DataFrame:
    """Return a safe stub for future Twitch chat collection.

    TODO: Use Twitch's official EventSub/API chat interfaces, or another
    interface explicitly permitted by Twitch, then aggregate messages into
    normalized chunks. This prototype sends no network request.
    """
    if chunk_duration_seconds <= 0:
        raise ValueError("chunk_duration_seconds must be greater than zero.")
    if not channel_name or not oauth_token:
        message = "Twitch channel name and OAuth token are required for a future connector."
    else:
        message = "Twitch connector scaffold only; no chat connection was opened."
    return empty_normalized_dataframe(message)

