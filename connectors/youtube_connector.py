"""Official YouTube Live Chat API connector."""

from __future__ import annotations

from datetime import datetime, timezone
import re
import time
from urllib.parse import parse_qs, urlparse

import pandas as pd
import requests

from .base_connector import empty_normalized_dataframe, normalize_comment_dataframe


YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


class YouTubeConnectorError(RuntimeError):
    """A readable error returned by the official YouTube API."""


def should_poll_youtube_room(
    action: str | None, room_state: dict, now_seconds: float
) -> bool:
    """Allow API calls only for explicit actions after the polling interval."""
    return bool(
        action in {"poll", "start_all", "start_room"}
        and room_state.get("running")
        and now_seconds >= float(room_state.get("next_poll_at", 0))
    )


def parse_youtube_video_id(value: str) -> str:
    """Extract an 11-character video ID from common YouTube URL formats."""
    candidate = value.strip()
    if VIDEO_ID_PATTERN.fullmatch(candidate):
        return candidate

    parsed = urlparse(candidate if "://" in candidate else f"https://{candidate}")
    host = parsed.netloc.lower().split(":")[0]
    path_parts = [part for part in parsed.path.split("/") if part]

    if host in {"youtu.be", "www.youtu.be"} and path_parts:
        video_id = path_parts[0]
    elif host.endswith("youtube.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif path_parts and path_parts[0] in {"live", "shorts", "embed"}:
            video_id = path_parts[1] if len(path_parts) > 1 else ""
        else:
            video_id = ""
    else:
        video_id = ""

    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise ValueError("Enter a valid YouTube live URL or 11-character video ID.")
    return video_id


def _api_get(resource: str, params: dict, timeout_seconds: int = 15) -> dict:
    """Call one official YouTube Data API endpoint and normalize errors."""
    try:
        response = requests.get(
            f"{YOUTUBE_API_BASE}/{resource}", params=params, timeout=timeout_seconds
        )
    except requests.RequestException as error:
        raise YouTubeConnectorError(f"Could not reach YouTube API: {error}") from error

    try:
        payload = response.json()
    except ValueError as error:
        raise YouTubeConnectorError("YouTube API returned an invalid response.") from error

    if not response.ok:
        api_error = payload.get("error", {})
        message = api_error.get("message", f"HTTP {response.status_code}")
        raise YouTubeConnectorError(f"YouTube API error: {message}")
    return payload


def get_youtube_video_metadata(video_id: str, api_key: str) -> dict:
    """Fetch safe video and live timing metadata with official videos.list."""
    if not api_key.strip():
        return {
            "video_id": parse_youtube_video_id(video_id),
            "title": None,
            "channel_title": None,
            "actual_start_time": None,
            "scheduled_start_time": None,
            "live_chat_id": None,
        }

    video_id = parse_youtube_video_id(video_id)
    payload = _api_get(
        "videos",
        {
            "part": "snippet,liveStreamingDetails",
            "id": video_id,
            "key": api_key.strip(),
        },
    )
    items = payload.get("items", [])
    if not items:
        raise YouTubeConnectorError(
            "The video was not found or is not accessible with this API key."
        )

    item = items[0]
    details = item.get("liveStreamingDetails", {})
    snippet = item.get("snippet", {})
    return {
        "video_id": video_id,
        "live_chat_id": details.get("activeLiveChatId"),
        "title": snippet.get("title", video_id),
        "channel_title": snippet.get("channelTitle", "Unknown channel"),
        "actual_start_time": details.get("actualStartTime"),
        "scheduled_start_time": details.get("scheduledStartTime"),
    }


def resolve_youtube_live_chat(youtube_url: str, api_key: str) -> dict:
    """Resolve a public live URL into video metadata and activeLiveChatId."""
    if not api_key.strip():
        raise ValueError("Enter a YouTube Data API key before starting monitoring.")
    metadata = get_youtube_video_metadata(youtube_url, api_key)
    if not metadata.get("live_chat_id"):
        raise YouTubeConnectorError(
            "This video has no active live chat. It may be offline, scheduled, "
            "ended, private, or chat may be disabled."
        )
    return metadata


def get_live_chat_id(video_id: str, api_key: str) -> str:
    """Return the active live chat ID using the official videos.list endpoint."""
    return resolve_youtube_live_chat(video_id, api_key)["live_chat_id"]


def poll_youtube_live_chat(
    live_chat_id: str,
    api_key: str,
    page_token: str | None = None,
) -> dict:
    """Poll new public chat messages and return YouTube's next poll interval."""
    params = {
        "part": "id,snippet,authorDetails",
        "liveChatId": live_chat_id,
        "maxResults": 200,
        "key": api_key.strip(),
    }
    if page_token:
        params["pageToken"] = page_token

    payload = _api_get("liveChat/messages", params)
    messages = []
    for item in payload.get("items", []):
        snippet = item.get("snippet", {})
        published_at = snippet.get("publishedAt")
        if not published_at:
            continue
        messages.append(
            {
                "message_id": item.get("id", ""),
                "published_at": published_at,
                "message_type": snippet.get("type", "unknown"),
            }
        )

    return {
        "messages": messages,
        "next_page_token": payload.get("nextPageToken"),
        "polling_interval_millis": max(
            1000, int(payload.get("pollingIntervalMillis", 5000))
        ),
        "offline_at": payload.get("offlineAt"),
    }


def poll_live_chat_messages(
    live_chat_id: str,
    api_key: str,
    page_token: str | None = None,
) -> dict:
    """Public connector name for one official liveChatMessages.list poll."""
    return poll_youtube_live_chat(live_chat_id, api_key, page_token)


def update_youtube_room_state(
    room_state: dict,
    api_key: str,
    chunk_duration_seconds: int,
) -> dict:
    """Poll one room and update its independent monitoring state.

    API credentials are accepted only as an argument and are never copied into
    the returned state. The caller decides when to poll, so this function does
    not create a background thread or an unbounded request loop.
    """
    if chunk_duration_seconds <= 0:
        raise ValueError("chunk_duration_seconds must be greater than zero.")
    if not api_key.strip():
        raise ValueError("Enter a YouTube Data API key before polling rooms.")

    updated = room_state.copy()
    updated.setdefault("messages", [])
    updated.setdefault("seen_message_ids", set())
    updated.setdefault("next_page_token", None)
    updated.setdefault("api_polls", 0)

    if not updated.get("live_chat_id"):
        metadata = get_youtube_video_metadata(updated["video_id"], api_key)
        updated.update(
            {
                "live_chat_id": metadata["live_chat_id"],
                "title": metadata["title"],
                "channel_title": metadata["channel_title"],
                "actual_start_time": metadata.get("actual_start_time"),
                "youtube_actual_start_time_utc": metadata.get("actual_start_time"),
                "scheduled_start_time": metadata.get("scheduled_start_time"),
            }
        )
        if not metadata.get("live_chat_id"):
            updated["running"] = False
            updated["last_error"] = (
                "This video has no active live chat. Live timing metadata was "
                "loaded when available."
            )
            return updated

    poll_result = poll_live_chat_messages(
        updated["live_chat_id"], api_key, updated.get("next_page_token")
    )
    seen_ids = set(updated["seen_message_ids"])
    messages = list(updated["messages"])
    for message in poll_result["messages"]:
        message_id = message["message_id"]
        if message_id and message_id not in seen_ids:
            seen_ids.add(message_id)
            messages.append(message)

    updated.update(
        {
            "messages": messages,
            "seen_message_ids": seen_ids,
            "next_page_token": poll_result["next_page_token"],
            "api_polls": int(updated["api_polls"]) + 1,
            "last_poll": datetime.now().astimezone().strftime("%H:%M:%S"),
            "polling_interval_millis": poll_result["polling_interval_millis"],
            "next_poll_at": time.time()
            + poll_result["polling_interval_millis"] / 1000,
            "last_error": None,
        }
    )
    if poll_result["offline_at"]:
        updated["running"] = False
        updated["last_error"] = "The live stream has ended."
    return updated


def ensure_room_chunks_up_to_now(
    room_state: dict,
    now_utc: datetime | pd.Timestamp | None,
    chunk_duration_seconds: int,
) -> dict:
    """Persist every wall-clock chunk, including windows with zero comments."""
    if chunk_duration_seconds <= 0:
        raise ValueError("chunk_duration_seconds must be greater than zero.")

    started_at = pd.to_datetime(
        room_state.get("monitor_started_at_utc")
        or room_state.get("monitor_started_at"),
        utc=True,
        errors="coerce",
    )
    if pd.isna(started_at):
        return room_state

    current_time = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    if current_time.tzinfo is None:
        current_time = current_time.tz_localize("UTC")
    else:
        current_time = current_time.tz_convert("UTC")
    elapsed_seconds = max(0.0, (current_time - started_at).total_seconds())
    expected_chunk_count = int(elapsed_seconds // chunk_duration_seconds) + 1

    records_by_id = {
        int(record["monitor_chunk_id"]): dict(record)
        for record in room_state.get("chunk_records", [])
        if "monitor_chunk_id" in record
    }
    for chunk_id in range(expected_chunk_count):
        if chunk_id in records_by_id:
            continue
        start = started_at + pd.Timedelta(
            seconds=chunk_id * chunk_duration_seconds
        )
        end = start + pd.Timedelta(seconds=chunk_duration_seconds)
        records_by_id[chunk_id] = {
            "monitor_chunk_id": chunk_id,
            "chunk_start_wall_time_utc": start.isoformat(),
            "chunk_end_wall_time_utc": end.isoformat(),
            "chunk_start_wall_time_jst": start.tz_convert("Asia/Tokyo").isoformat(),
            "chunk_end_wall_time_jst": end.tz_convert("Asia/Tokyo").isoformat(),
            "comment_count": 0,
        }

    records = [records_by_id[index] for index in sorted(records_by_id)]
    for record in records:
        record["comment_count"] = 0
    for message in room_state.get("messages", []):
        published_at = pd.to_datetime(
            message.get("published_at"), utc=True, errors="coerce"
        )
        if pd.isna(published_at) or published_at < started_at:
            continue
        chunk_id = int(
            (published_at - started_at).total_seconds() // chunk_duration_seconds
        )
        if 0 <= chunk_id < len(records):
            records[chunk_id]["comment_count"] += 1

    room_state["chunk_records"] = records
    room_state["chunk_counts"] = [
        int(record["comment_count"]) for record in records
    ]
    room_state["observed_chunk_count"] = len(records)
    room_state["current_monitor_chunk_id"] = expected_chunk_count - 1
    return room_state


def room_state_to_chunk_dataframe(
    room_id: str,
    room_state: dict,
    chunk_duration_seconds: int,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Convert one monitored room into zero-filled normalized chunks."""
    ensure_room_chunks_up_to_now(
        room_state, now or datetime.now(timezone.utc), chunk_duration_seconds
    )
    records = room_state.get("chunk_records", [])
    if not records:
        return empty_normalized_dataframe("This room has not started monitoring yet.")
    rows = [
        {
            "chunk_id": int(record["monitor_chunk_id"]),
            "start_time": record["chunk_start_wall_time_utc"],
            "end_time": record["chunk_end_wall_time_utc"],
            "room_id": room_id,
            "comment_count": int(record["comment_count"]),
        }
        for record in records
    ]
    return normalize_comment_dataframe(pd.DataFrame(rows))


def messages_to_chunk_dataframe(
    messages: list[dict],
    video_id: str,
    chunk_duration_seconds: int,
    stream_start_time: str | None = None,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Aggregate timestamped messages into zero-filled detection chunks."""
    if chunk_duration_seconds <= 0:
        raise ValueError("chunk_duration_seconds must be greater than zero.")
    if not messages:
        return empty_normalized_dataframe("No live chat messages have arrived yet.")

    timestamps = pd.to_datetime(
        [message["published_at"] for message in messages], utc=True, errors="coerce"
    )
    timestamps = timestamps[~timestamps.isna()]
    if timestamps.empty:
        return empty_normalized_dataframe("No timestamped chat messages were returned.")

    if stream_start_time:
        origin = pd.to_datetime(stream_start_time, utc=True, errors="coerce")
    else:
        origin = timestamps.min().floor(f"{chunk_duration_seconds}s")
    if pd.isna(origin):
        origin = timestamps.min()

    current_time = pd.Timestamp(now or datetime.now(timezone.utc))
    if current_time.tzinfo is None:
        current_time = current_time.tz_localize("UTC")
    else:
        current_time = current_time.tz_convert("UTC")

    chunk_ids = ((timestamps - origin).total_seconds() // chunk_duration_seconds).astype(int)
    counts = pd.Series(chunk_ids).value_counts().to_dict()
    maximum_chunk = max(int(max(chunk_ids)), int((current_time - origin).total_seconds() // chunk_duration_seconds))
    minimum_chunk = max(0, int(min(chunk_ids)))
    rows = []
    room_id = f"youtube_{video_id}"
    for chunk_id in range(minimum_chunk, maximum_chunk + 1):
        start = origin + pd.Timedelta(seconds=chunk_id * chunk_duration_seconds)
        end = start + pd.Timedelta(seconds=chunk_duration_seconds)
        rows.append(
            {
                "chunk_id": chunk_id,
                "start_time": start.isoformat(),
                "end_time": end.isoformat(),
                "room_id": room_id,
                "comment_count": int(counts.get(chunk_id, 0)),
            }
        )
    return normalize_comment_dataframe(pd.DataFrame(rows))


def fetch_youtube_live_chat(
    video_id: str,
    api_key: str,
    chunk_duration_seconds: int,
) -> pd.DataFrame:
    """Fetch one live-chat snapshot for programmatic connector compatibility."""
    if not video_id or not api_key:
        return empty_normalized_dataframe(
            "Enter a YouTube live URL and API key to start monitoring."
        )

    metadata = resolve_youtube_live_chat(video_id, api_key)
    poll_result = poll_youtube_live_chat(metadata["live_chat_id"], api_key)
    data = messages_to_chunk_dataframe(
        poll_result["messages"],
        metadata["video_id"],
        chunk_duration_seconds,
        metadata.get("actual_start_time"),
    )
    data.attrs["youtube_metadata"] = metadata
    data.attrs["next_page_token"] = poll_result["next_page_token"]
    data.attrs["polling_interval_millis"] = poll_result["polling_interval_millis"]
    return data
