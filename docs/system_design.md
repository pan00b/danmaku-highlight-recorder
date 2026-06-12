# System Design

## 1. Architecture Overview

The prototype separates data acquisition, normalization, detection, presentation, and persistence.

```text
Data source connector
        |
        v
Normalized comment chunks
        |
        v
Detection engine (main.py)
        |
        +--> Streamlit dashboard (app.py)
        +--> CLI output
        `--> Results and session history
```

`main.py` owns the detection rules and is shared by the CLI, Demo Mode, Sample CSV mode, and YouTube mode. This keeps UI state and platform-specific code out of the detection engine.

## 2. Standard Data Format

Every connector returns a pandas DataFrame with:

- `chunk_id`
- `start_time`
- `end_time`
- `room_id`
- `comment_count`

The detector depends only on this format. New compliant connectors can reuse the existing detection and visualization layers.

## 3. Data Source Connector Design

`connectors/base_connector.py` validates and normalizes frames. `csv_connector.py` provides the production-ready local path. `youtube_connector.py` uses the official YouTube Data API and maintains per-room polling data. Twitch, Bilibili, and OCR files intentionally remain safe extension stubs.

API keys and tokens are never written to output files. Saved connector summaries contain only non-secret flags and identifiers.

## 4. Synchronized Event Mode

This mode targets several rooms watching the same event.

1. Pivot selected rooms by `chunk_id`.
2. Sum counts into `total_comment_count`.
3. Calculate a total threshold and room-specific thresholds.
4. Count rooms whose current activity exceeds their room threshold.
5. Trigger only when the total exceeds its threshold and `active_room_count >= min_active_rooms`.

Requiring synchronized reactions makes isolated room noise less likely to become a highlight.

## 5. Independent Room Mode

This mode targets unrelated streams. Each room independently owns:

- Threshold history
- Ring buffer
- `NORMAL`, `RECORDING`, and `COOLDOWN` state
- Highlight output

Highlights include the concrete `room_id` and its readable display name.

## 6. Warm-up Period

The first `warmup_chunks` observations learn a baseline but cannot trigger highlights. Room Cards show **Learning** during this phase. This prevents startup noise and insufficient history from being treated as meaningful spikes.

## 7. Rolling Threshold

For each current chunk, the rolling threshold is calculated from up to `rolling_window_chunks` previous observations:

```text
threshold = historical mean + std_multiplier * historical standard deviation
```

The current and future chunks are excluded. This causal rule is essential for a credible real-time simulation and avoids data leakage. A global threshold mode remains available for offline comparison.

## 8. Ring Buffer

The pre-highlight buffer size is:

```text
ceil(pre_highlight_seconds / chunk_duration_seconds)
```

While the detector is in `NORMAL`, a bounded `deque` stores recent chunks. On a spike, buffered chunks and the current chunk enter the highlight. After activity falls, `COOLDOWN` preserves:

```text
ceil(post_highlight_seconds / chunk_duration_seconds)
```

additional chunks before returning to `NORMAL`.

## 9. Demo Mode

Demo Mode reads the sample CSV but only exposes rows where `chunk_id <= demo_current_chunk`. Advancing the demo changes the observable dataset, then reuses the same detection engine as other modes.

Compared with Sample CSV mode:

- Sample CSV processes all rows immediately.
- Demo Mode reveals chunks step by step.
- Demo thresholds never use unobserved future rows.
- Reset clears progress and stale highlight state.

This makes the system demonstrable without credentials or a live stream.

## 10. Room Cards UI

The Streamlit dashboard uses readable display names while preserving internal room IDs in Details. Cards show:

- 16:9 YouTube preview or Demo placeholder
- Learning, Normal, Near threshold, Spike, or Recording status
- Current count, threshold, chunk, and accumulated messages
- Optional per-room controls and diagnostic details

The Overall Summary aggregates room count, running state, messages, highlights, and global status. Plotly charts use display names and provide interactive hover details.

## 11. Save Results And History

`save_highlight_results` creates:

- `highlight_summary.csv`
- `highlight_NNN.txt`
- `params.json`

`session_history.py` stores timestamped snapshots under `data/sessions/` with:

- `session_meta.json`
- `params.json`
- `comment_curve.csv`
- Highlight summary and detail files

Missing output directories are created automatically. Runtime outputs are ignored by Git, while `.gitkeep` files preserve the directory structure.

### Highlight Presentation Model

The current Highlights tab, saved text reports, summary CSV, and History page use
the same result vocabulary: detection reason, readable room name, start/end time,
duration, chunk range, peak comment count, threshold at peak, and active room
count. Raw per-chunk and per-room values are kept in expandable details so the
main dashboard remains scannable.

History loading is defensive. Missing optional files, legacy columns, empty
summaries, unavailable `actualStartTime`, and absent VOD links produce readable
empty states rather than stopping the Streamlit app.

## 12. Current Limitations

- Streamlit is not a persistent background monitoring service.
- YouTube monitoring depends on official API credentials and quota.
- No raw video is downloaded or recorded.
- No database or distributed queue is used.
- Twitch, Bilibili, and OCR connectors are not operational.
- Threshold-based detection does not understand semantic context.

## 13. Time Display Design

The original UI exposed `chunk_id` as the main time indicator. This is ambiguous for a monitor that can start long after the live stream begins: monitor chunk 4 means the fourth observed monitoring window, not the fourth window of the whole broadcast.

The main UI therefore exposes only two user-facing concepts:

- **Monitor Time**: elapsed time since monitoring began.
- **Live Time**: elapsed time since the broadcast actually began.

Detailed fields such as monitor chunk ID, UTC start metadata, JST wall time, internal room ID, and VOD URLs remain in Details and saved outputs.

Monitor time is calculated causally:

```text
monitor_elapsed_seconds = monitor_chunk_id * chunk_duration_seconds
```

For YouTube, Live Time is calculated when the official `videos.list` response includes `liveStreamingDetails.actualStartTime`:

```text
live_elapsed_seconds = chunk_wall_time_utc - actualStartTime
```

Sample CSV and Demo Mode treat their `HH:MM:SS` values as simulated Live Time. They do not invent a real JST wall-clock value.

Generated YouTube VOD links use the approximate Live Time as a `t=` parameter. Accuracy still depends on API timestamps, stream processing delay, DVR availability, clock alignment, and whether the archived video keeps the same timing. If `actualStartTime` is missing, the app displays `unavailable` and does not generate a misleading VOD timestamp.

### UI Refresh And API Polling

Running YouTube rooms and Demo Mode schedule a lightweight Streamlit UI rerun about once per second. Each rerun calculates Live Time from YouTube `actualStartTime` and Monitor Time from the room's persistent `monitor_started_at_utc`.

The refresh timer does not call the YouTube API. API polling is guarded separately and occurs only for explicit `Poll Once`, `Start All`, or `Start room` actions after the room's `next_poll_at` interval allows it. This prevents the display clock from consuming API quota.

Starting an already known room does not overwrite its monitor start timestamp. Stopping preserves the timestamp, while Clear Session creates fresh room state and removes it.

### Warm-up Status Priority

Room status follows this order:

1. Idle when monitoring has not started.
2. Learning / Warm-up while observed chunks are inside the configured warm-up period or the threshold is unavailable.
3. Recording when an active post-warm-up highlight includes the current chunk.
4. Spike, Near threshold, or Normal according to the valid threshold.

Highlight triggers already exclude warm-up rows, so the UI state and detector enforce the same baseline-learning rule.

During warm-up, missing thresholds remain unavailable and cannot trigger a
highlight. After YouTube warm-up completes, an all-zero baseline receives the
minimum threshold `1.0`; this allows the room to become Normal without creating a
false Recording state. The latest calculated `observed_chunk_count`,
`chunk_counts`, `threshold`, `window_mean`, `status`, `recording`, and
`warmup_finished` values are written back to each YouTube room state after every
detection rerun.

### Unified Session History

All data sources use `save_monitoring_session`. A session is valid even when it contains zero highlights. Each saved session includes metadata, parameters, a per-room normalized comment curve, a highlight summary with stable headers, and optional highlight detail files.

The normalized curve stores display names, video IDs, monitor chunk IDs, UTC/JST wall time, Live Time, Monitor Time, comment counts, thresholds, and status. History continues to read older wide-format session curves for backward compatibility while new Sample, Demo, and YouTube sessions share the normalized format.

## 14. Future Extension: MP4 Clipping With ffmpeg

A later phase could maintain timestamp-aligned video segments and pass detected start/end times to ffmpeg for clipping and merging. That work is intentionally outside the current prototype. It must respect platform terms, media rights, synchronization accuracy, storage limits, and failure recovery.
