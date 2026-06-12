# Danmaku Highlight Recorder

A Python and Streamlit prototype that detects exciting live-stream moments from synchronized comment-count spikes across multiple rooms.

The project focuses on comment statistics and highlight time ranges. It does not save video files.

## Features

- Multi-room comment activity monitoring
- Product-style Streamlit dashboard with Room Status Cards
- Warm-up period for baseline learning
- Causal rolling thresholds that never use future chunks
- Pre-highlight ring buffer and post-highlight cooldown
- Demo Mode that runs without API keys
- Official YouTube Live Chat API connector prototype
- Result export and local monitoring history
- Plotly charts for totals, rooms, thresholds, warm-up, and highlights
- Product-style Highlight Cards with readable reasons, time ranges, peak data,
  threshold comparisons, active-room counts, and expandable reactions

## Detection Modes

### Synchronized Event Mode

Designed for rooms watching the same match, event, or broadcast. A highlight requires both a total-comment spike and a configurable minimum number of rooms reacting at the same time. This reduces false positives caused by activity in only one room.

### Independent Room Mode

Designed for rooms streaming unrelated content. Each room maintains its own threshold, ring buffer, recording state, and highlight list.

## Data Sources

### Sample CSV

Loads the complete bundled dataset and detects all highlights in one pass.

### Demo Mode

Simulates real-time monitoring with `sample_danmaku.csv`. Each step exposes another chunk so Room Cards, thresholds, charts, and highlight states change over time without using future data.

### YouTube Live Chat API

Uses the official YouTube Data API when the user provides their own API key and live video IDs. Multiple rooms have independent polling state, page tokens, message buffers, and counters. API credentials remain in the current Streamlit session and are not written to result files.

Twitch, Bilibili, and OCR connectors are extension stubs only.

## Demo Mode Usage

1. Start the dashboard with `streamlit run app.py` or double-click `run_app.bat`.
2. Select **Demo Mode** in the sidebar.
3. Choose either detection mode.
4. Use **Start Demo**, **Next Chunk**, **Pause Demo**, and **Reset Demo**.
5. Watch the Room Cards and Plotly charts change as new chunks become observable.
6. Save the current snapshot to test Results and History.

Demo Mode does not connect to a real platform. It is intended for local demonstrations, interviews, and debugging.

## Installation

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## How To Run

Generate deterministic multi-room sample data:

```powershell
python generate_sample_data.py
```

Run the command-line detector:

```powershell
python main.py
```

Open the dashboard:

```powershell
streamlit run app.py
```

Run the pre-delivery validation:

```powershell
python validate_project.py
```

On Windows, `run_app.bat` starts the dashboard and `run_demo_check.bat` runs the complete local validation sequence.

## Data Format

All connectors normalize data to the same schema:

| Column | Meaning |
| --- | --- |
| `chunk_id` | Sequential time-window identifier |
| `start_time` | Chunk start timestamp |
| `end_time` | Chunk end timestamp |
| `room_id` | Internal room identifier |
| `comment_count` | Comments observed in that chunk |

The bundled sample contains 60 ten-second chunks for three rooms, synchronized highlight regions, and isolated single-room noise.

## Time Concepts

- **Monitor Time** is the time elapsed since the user started the current monitoring session.
- **Live Time** is the time elapsed since the live stream actually started.
- Monitor chunk IDs are relative to the monitoring session and should not be used alone to locate VOD playback.
- Sample CSV and Demo Mode use the CSV `start_time` and `end_time` values as simulated Live Time.
- When YouTube `actualStartTime` is available, the dashboard calculates approximate Live Time and generates VOD links with timestamp parameters.
- If `actualStartTime` is unavailable, Live Time is shown as `unavailable`; wall-clock JST and Monitor Time are still retained when possible.

Room Cards keep the main view simple by showing Live Time and Monitor Time. Internal chunk IDs, UTC metadata, video IDs, and VOD URLs remain in Details and exported result files.

While a YouTube room or Demo Mode is running, the UI refreshes its clock display approximately once per second. This UI auto-refresh is separate from YouTube API polling: it does not request live-chat messages every second. API calls remain limited to explicit start/poll actions and YouTube's polling interval.

New monitoring sessions begin in the **Learning / Warm-up** state. Warm-up chunks build the baseline and cannot trigger highlights. Normal, Near threshold, Spike, and Recording states are available only after the warm-up requirement is satisfied and a valid threshold exists.

Thresholds that are missing, NaN, zero, or negative are treated as unavailable. They display as `Learning baseline...` and cannot trigger Recording. Each YouTube room keeps its own observed chunks, threshold, rolling mean, warm-up completion, and recording state, which are recalculated after every observed chunk.

Save Results uses one session format for Sample CSV, Demo Mode, and YouTube. YouTube sessions are saved even when no highlight is detected, so History can still show room activity, API polls, timing, and the zero-highlight result.

## Result Presentation

The Highlights tab starts with a readable timeline and then shows one card per
detected interval. Each card explains the detection reason, room, start/end time,
duration, peak chunk, peak comment count, threshold at the peak, and active room
count. Included chunks, per-room reactions, and available VOD links remain inside
an expandable Details area.

History reuses the same card format. New and legacy sessions degrade gracefully
when optional fields, VOD timestamps, or detail files are unavailable.

`highlight_summary.csv` remains machine-readable. Each `highlight_NNN.txt` is a
human-readable report organized into Time, Peak, Included chunks, and Per-room
reaction sections.

## Screenshots

### Monitor Dashboard

![Monitor dashboard](docs/dashboard-monitor.png)

### Interactive Charts

![Charts dashboard](docs/dashboard-charts.png)

The Plotly charts provide hover details for chunk, time, count, and threshold. They also mark the warm-up region, detected highlight intervals, and the current Demo Mode position.

## Project Structure

```text
danmaku-highlight-recorder/
|-- app.py
|-- main.py
|-- generate_sample_data.py
|-- validate_project.py
|-- session_history.py
|-- sample_danmaku.csv
|-- connectors/
|-- data/sessions/
|-- results/
|-- docs/system_design.md
|-- PROJECT_SUMMARY_JA.md
|-- GITHUB_CHECKLIST.md
|-- run_app.bat
`-- run_demo_check.bat
```

## Limitations

- This remains a prototype, not a production monitoring service.
- Current outputs are comment statistics and highlight time ranges, not MP4 clips.
- YouTube monitoring requires the user's official API key and available quota.
- Streamlit polling is user-driven and not a durable background worker.
- Twitch, Bilibili, and OCR data acquisition are not implemented.
- Statistical spike detection can still produce false positives or miss context-specific moments.

## Future Work

- MP4 segment clipping and merging with ffmpeg
- Durable scheduled polling and retry handling
- Official integrations for additional platforms
- Cross-room clock synchronization
- More advanced anomaly detection and evaluation metrics
- Automated tests for longer live sessions

## Compliance Note

This project does not bypass platform restrictions.

This project does not download or record YouTube videos.

Real platform integration should use official APIs or permitted interfaces only.

Current MP4 export is not implemented.
