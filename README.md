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
