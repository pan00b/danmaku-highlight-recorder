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

## 12. Current Limitations

- Streamlit is not a persistent background monitoring service.
- YouTube monitoring depends on official API credentials and quota.
- No raw video is downloaded or recorded.
- No database or distributed queue is used.
- Twitch, Bilibili, and OCR connectors are not operational.
- Threshold-based detection does not understand semantic context.

## 13. Future Extension: MP4 Clipping With ffmpeg

A later phase could maintain timestamp-aligned video segments and pass detected start/end times to ffmpeg for clipping and merging. That work is intentionally outside the current prototype. It must respect platform terms, media rights, synchronization accuracy, storage limits, and failure recovery.
