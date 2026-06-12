"""Data source connectors that normalize comments for highlight detection."""

from .base_connector import NORMALIZED_COLUMNS, empty_normalized_dataframe
from .bilibili_connector import fetch_bilibili_live_comments
from .csv_connector import load_from_csv
from .ocr_connector import estimate_comment_count_from_screen
from .twitch_connector import fetch_twitch_chat
from .youtube_connector import (
    fetch_youtube_live_chat,
    get_youtube_video_metadata,
    should_poll_youtube_room,
)

__all__ = [
    "NORMALIZED_COLUMNS",
    "empty_normalized_dataframe",
    "estimate_comment_count_from_screen",
    "fetch_bilibili_live_comments",
    "fetch_twitch_chat",
    "fetch_youtube_live_chat",
    "get_youtube_video_metadata",
    "should_poll_youtube_room",
    "load_from_csv",
]
