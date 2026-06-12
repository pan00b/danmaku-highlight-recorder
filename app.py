"""Streamlit UI for the multi-room danmaku highlight prototype."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from connectors import (
    estimate_comment_count_from_screen,
    fetch_bilibili_live_comments,
    fetch_twitch_chat,
    fetch_youtube_live_chat,
    load_from_csv,
)
from connectors.youtube_connector import (
    YouTubeConnectorError,
    ensure_room_chunks_up_to_now,
    parse_youtube_video_id,
    room_state_to_chunk_dataframe,
    should_poll_youtube_room,
    update_youtube_room_state,
)
from main import (
    DetectionParams,
    RESULTS_DIR,
    SAMPLE_FILE,
    format_elapsed_time,
    run_detection,
    save_highlight_results,
)
from session_history import (
    list_monitoring_sessions,
    load_monitoring_session,
    save_monitoring_session,
)

MODE_LABELS = {
    "Synchronized Event Mode": "synchronized_event",
    "Independent Room Mode": "independent_room",
}
MODE_DISPLAY = {value: key for key, value in MODE_LABELS.items()}
DATA_SOURCES = [
    "Sample CSV",
    "Demo Mode",
    "YouTube Live Chat API",
    "Twitch Chat / IRC",
    "Bilibili Live Open Platform",
    "OCR Fallback Prototype",
]


st.set_page_config(
    page_title="Danmaku Highlight Recorder",
    page_icon="DH",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #f7f8fa; color: #111827; }
    [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #d9dee5; }
    h1, h2, h3 { letter-spacing: 0; color: #17202a; }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] label p,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #17202a !important;
    }
    [data-testid="stSidebar"] [data-testid="stTextArea"] textarea {
        min-height: 150px !important;
        color: #17202a !important;
        background: #ffffff !important;
        border: 2px solid #1677a6 !important;
        border-radius: 6px !important;
        padding: 12px !important;
        box-shadow: 0 0 0 3px rgba(22, 119, 166, 0.08);
    }
    [data-testid="stSidebar"] [data-testid="stTextArea"] textarea:focus {
        border-color: #0b5f88 !important;
        box-shadow: 0 0 0 3px rgba(22, 119, 166, 0.18) !important;
    }
    [data-testid="stSidebar"] [data-testid="stTextArea"] textarea::placeholder {
        color: #6b7785 !important;
        opacity: 1 !important;
    }
    [data-testid="stIFrame"] {
        width: 100% !important;
        aspect-ratio: 16 / 9 !important;
        height: auto !important;
        min-height: 0 !important;
        border: 1px solid #d9dee5;
        border-radius: 8px;
        overflow: hidden;
        background: #111;
    }
    [data-testid="stIFrame"] iframe {
        width: 100% !important;
        height: 100% !important;
        aspect-ratio: 16 / 9 !important;
        display: block;
    }
    .video-placeholder {
        width: 100%; aspect-ratio: 16 / 9; border-radius: 8px;
        border: 1px solid #d9dee5; background: #111; color: #c8d0d9;
        display: flex; align-items: center; justify-content: center;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #d9dee5;
        border-top: 4px solid #1677a6;
        border-radius: 8px;
        padding: 14px 16px;
        box-shadow: 0 2px 8px rgba(17, 24, 39, 0.04);
    }
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #17202a !important;
    }
    div.stButton > button { border-radius: 6px; font-weight: 700; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 8px; border-bottom: 1px solid #e5e7eb;
    }
    [data-testid="stTabs"] button[role="tab"] {
        padding: 10px 14px; font-weight: 700;
    }
    .dashboard-header {
        display:flex; align-items:flex-end; justify-content:flex-end;
        gap:18px; margin: 4px 0 18px 0;
    }
    .dashboard-pills { display:flex; flex-wrap:wrap; gap:8px; justify-content:flex-end; }
    .dashboard-pill {
        display:inline-block; padding:6px 10px; border:1px solid #d9dee5;
        border-radius:999px; background:#ffffff; color:#374151;
        font-size:12px; font-weight:700;
    }
    .prototype-note {
        border-left: 4px solid #d49a16;
        background: #fffaf0;
        padding: 10px 14px;
        color: #523c0b;
        margin-bottom: 18px;
    }
    .room-status-card {
        background: #ffffff;
        border: 1px solid #d9dee5;
        border-radius: 6px;
        padding: 14px 16px;
        min-height: 210px;
        margin-bottom: 12px;
    }
    .room-status-card h4 { margin: 0 0 10px 0; color: #17202a; }
    .room-status-card p { margin: 5px 0; color: #364152; }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_ui_data(uploaded_file) -> pd.DataFrame:
    """Read uploaded CSV bytes, or use the bundled sample data."""
    if uploaded_file is None:
        return load_from_csv(SAMPLE_FILE)

    return load_from_csv(BytesIO(uploaded_file.getvalue()))


def style_plotly_figure(
    figure: go.Figure,
    title: str,
    y_title: str,
    x_title: str = "Chunk ID",
) -> go.Figure:
    """Apply one restrained dashboard style to monitoring charts."""
    figure.update_layout(
        title={"text": title, "x": 0.01, "xanchor": "left"},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin=dict(l=45, r=24, t=65, b=45),
        height=430,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_title=x_title,
        yaxis_title=y_title,
    )
    figure.update_xaxes(showgrid=False, zeroline=False)
    figure.update_yaxes(gridcolor="#e8edf2", zeroline=False)
    return figure


def chart_x_title(result: dict) -> str:
    """Clarify that chunk IDs are relative to the current monitoring session."""
    if result.get("params", {}).get("data_source") == "YouTube Live Chat API":
        return "Monitor Chunk ID"
    return "Chunk ID / Simulated Live Time"


def chart_time_customdata(
    timeline: pd.DataFrame, threshold_values: pd.Series | None = None
) -> pd.DataFrame:
    """Return the compact time context shown in Plotly hover labels."""
    unavailable = pd.Series("unavailable", index=timeline.index)
    live = timeline["live_time_formatted"] if "live_time_formatted" in timeline else unavailable
    monitor = (
        timeline["monitor_time_formatted"]
        if "monitor_time_formatted" in timeline
        else unavailable
    )
    jst = timeline["wall_time_jst"] if "wall_time_jst" in timeline else unavailable
    threshold = threshold_values if threshold_values is not None else unavailable
    return pd.DataFrame(
        {
            "live": live.fillna("unavailable"),
            "monitor": monitor.fillna("unavailable"),
            "jst": jst.fillna("unavailable"),
            "threshold": threshold.fillna("unavailable"),
        }
    )


def build_total_chart(result: dict) -> go.Figure:
    """Build an interactive total-count, threshold and highlight chart."""
    timeline = result["timeline"]
    figure = go.Figure()
    custom_time = chart_time_customdata(timeline, timeline.get("total_threshold"))
    figure.add_trace(go.Scatter(
        x=timeline["chunk_id"], y=timeline["total_comment_count"],
        name="Total comments", mode="lines+markers",
        line=dict(color="#1677a6", width=3), marker=dict(size=5),
        customdata=custom_time,
        hovertemplate=(
            "Monitor chunk %{x}<br>Live Time %{customdata[0]}<br>"
            "Monitor Time %{customdata[1]}<br>JST %{customdata[2]}<br>"
            "Count %{y}<br>Threshold %{customdata[3]}<extra></extra>"
        ),
    ))
    figure.add_trace(go.Scatter(
        x=timeline["chunk_id"], y=timeline["total_threshold"],
        name="Threshold", mode="lines",
        line=dict(color="#d64545", width=2, dash="dash"),
        hovertemplate="Chunk %{x}<br>Threshold %{y:.2f}<extra></extra>",
    ))
    warmup_rows = timeline[timeline["is_warmup"]]
    if not warmup_rows.empty:
        figure.add_vrect(
            x0=warmup_rows["chunk_id"].min(), x1=warmup_rows["chunk_id"].max(),
            fillcolor="#94a3b8", opacity=0.14, line_width=0,
            annotation_text="Warm-up", annotation_position="top left",
        )
    for highlight in result["highlights"]:
        figure.add_vrect(
            x0=highlight["start_chunk"], x1=highlight["end_chunk"],
            fillcolor="#ef4444", opacity=0.12, line_width=0,
        )
    if result["highlights"]:
        figure.add_trace(go.Scatter(
            x=[item.get("peak_chunk") for item in result["highlights"]],
            y=[
                item.get("max_total_comment_count", item.get("max_comment_count", 0))
                for item in result["highlights"]
            ],
            name="Highlight peaks",
            mode="markers",
            marker=dict(color="#dc2626", size=11, symbol="diamond"),
            hovertemplate="Peak chunk %{x}<br>Comments %{y}<extra></extra>",
        ))
    current_chunk = result.get("params", {}).get("demo_current_chunk")
    if current_chunk is None and not timeline.empty:
        current_chunk = int(timeline["chunk_id"].iloc[-1])
    if current_chunk is not None:
        figure.add_vline(
            x=current_chunk, line_color="#111827", line_width=2, line_dash="dot",
            annotation_text="Current", annotation_position="top right",
        )
    return style_plotly_figure(
        figure, "Total comment activity", "Comments", chart_x_title(result)
    )


def room_display_names_for(result: dict) -> dict[str, str]:
    """Return readable labels while preserving internal room IDs in data."""
    names = result.get("params", {}).get("room_display_names", {}) or {}
    return {
        room_id: names.get(room_id, room_id)
        for room_id in result.get("params", {}).get("selected_rooms", [])
    }


def build_room_chart(result: dict) -> go.Figure:
    """Build an interactive per-room activity and threshold chart."""
    timeline = result["timeline"]
    rooms = result["params"]["selected_rooms"]
    display_names = room_display_names_for(result)
    colors = ["#1677a6", "#c0392b", "#248f5a", "#8055a6", "#d27a18"]
    figure = go.Figure()
    for index, room in enumerate(rooms):
        color = colors[index % len(colors)]
        threshold_column = f"{room}_threshold"
        custom_time = chart_time_customdata(
            timeline,
            timeline[threshold_column] if threshold_column in timeline else None,
        )
        figure.add_trace(go.Scatter(
            x=timeline["chunk_id"], y=timeline[room], mode="lines+markers",
            name=display_names[room], line=dict(color=color, width=2.4),
            marker=dict(size=4),
            customdata=custom_time,
            hovertemplate=(
                f"{display_names[room]}<br>Monitor chunk %{{x}}<br>"
                "Live Time %{customdata[0]}<br>Monitor Time %{customdata[1]}<br>"
                "JST %{customdata[2]}<br>Comments %{y}<br>"
                "Threshold %{customdata[3]}<extra></extra>"
            ),
        ))
        figure.add_trace(go.Scatter(
            x=timeline["chunk_id"], y=timeline[f"{room}_threshold"], mode="lines",
            name=f"{display_names[room]} threshold",
            line=dict(color=color, width=1.4, dash="dash"), opacity=0.65,
            hovertemplate=f"{display_names[room]} threshold<br>Chunk %{{x}}<br>%{{y:.2f}}<extra></extra>",
        ))
        room_highlights = [
            item
            for item in result["highlights"]
            if item.get("room_id") in {room, "multiple_rooms"}
        ]
        for highlight in room_highlights:
            figure.add_vrect(
                x0=highlight["start_chunk"], x1=highlight["end_chunk"],
                fillcolor="#ef4444", opacity=0.08, line_width=0,
            )
        if room_highlights:
            peak_chunks = [item.get("peak_chunk") for item in room_highlights]
            peak_values = []
            for peak_chunk in peak_chunks:
                peak_row = timeline[timeline["chunk_id"] == peak_chunk]
                peak_values.append(
                    int(peak_row[room].iloc[0]) if not peak_row.empty else 0
                )
            figure.add_trace(go.Scatter(
                x=peak_chunks,
                y=peak_values,
                name=f"{display_names[room]} peaks",
                mode="markers",
                marker=dict(color=color, size=10, symbol="diamond"),
                hovertemplate=(
                    f"{display_names[room]} peak<br>Chunk %{{x}}<br>"
                    "Comments %{y}<extra></extra>"
                ),
            ))
    warmup_rows = timeline[timeline["is_warmup"]]
    if not warmup_rows.empty:
        figure.add_vrect(
            x0=warmup_rows["chunk_id"].min(), x1=warmup_rows["chunk_id"].max(),
            fillcolor="#94a3b8", opacity=0.12, line_width=0,
            annotation_text="Warm-up", annotation_position="top left",
        )
    current_chunk = result.get("params", {}).get("demo_current_chunk")
    if current_chunk is None and not timeline.empty:
        current_chunk = int(timeline["chunk_id"].iloc[-1])
    if current_chunk is not None:
        figure.add_vline(
            x=current_chunk, line_color="#111827", line_width=2, line_dash="dot",
            annotation_text="Current", annotation_position="top right",
        )
    return style_plotly_figure(
        figure, "Per-room activity", "Comments", chart_x_title(result)
    )


def build_threshold_chart(result: dict) -> go.Figure:
    """Build a focused threshold-history chart for tuning detection."""
    timeline = result["timeline"]
    figure = go.Figure()
    if result["params"]["detection_mode"] == "synchronized_event":
        figure.add_trace(go.Scatter(
            x=timeline["chunk_id"], y=timeline["total_threshold"],
            name="Total threshold", mode="lines",
            line=dict(color="#d64545", width=2.5, dash="dash"),
        ))
    display_names = room_display_names_for(result)
    colors = ["#1677a6", "#248f5a", "#8055a6", "#d27a18", "#c0392b"]
    for index, room in enumerate(result["params"]["selected_rooms"]):
        threshold_column = f"{room}_threshold"
        if threshold_column not in timeline:
            continue
        figure.add_trace(go.Scatter(
            x=timeline["chunk_id"], y=timeline[threshold_column],
            name=f"{display_names[room]} threshold", mode="lines",
            line=dict(color=colors[index % len(colors)], width=1.8),
        ))
    return style_plotly_figure(
        figure, "Threshold history", "Threshold", chart_x_title(result)
    )


def highlight_summary_table(
    highlights: list[dict], display_names: dict[str, str] | None = None
) -> pd.DataFrame:
    """Create a readable timeline table without exposing storage field names."""
    columns = [
        "Highlight ID",
        "Mode",
        "Room",
        "Start",
        "End",
        "Duration",
        "Peak",
        "Reason",
    ]
    display_names = display_names or {}
    rows = []
    for highlight in highlights:
        room_name = (
            "Multiple rooms"
            if highlight.get("room_id") == "multiple_rooms"
            else display_names.get(
                highlight.get("room_id"), highlight.get("room_id", "Unknown room")
            )
        )
        start = highlight.get("live_start_time_formatted") or highlight.get(
            "monitor_start_time_formatted", "unavailable"
        )
        end = highlight.get("live_end_time_formatted") or highlight.get(
            "monitor_end_time_formatted", "unavailable"
        )
        duration = max(
            0,
            int(highlight.get("monitor_end_elapsed_seconds", 0) or 0)
            - int(highlight.get("monitor_start_elapsed_seconds", 0) or 0),
        )
        peak_count = highlight.get(
            "max_total_comment_count", highlight.get("max_comment_count", 0)
        )
        rows.append(
            {
                "Highlight ID": str(highlight.get("highlight_id", "highlight")).replace(
                    "highlight_", "Highlight "
                ).title(),
                "Mode": highlight.get("detection_mode", "unknown"),
                "Room": room_name,
                "Start": start,
                "End": end,
                "Duration": f"{duration}s",
                "Peak": f"chunk {highlight.get('peak_chunk', 'unavailable')} · {peak_count}",
                "Reason": highlight.get("detected_reason", "Comment spike detected."),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def highlight_chunk_detail_table(highlight: dict) -> pd.DataFrame:
    """Build a human-readable included-chunk table for one current result."""
    mode = highlight.get("detection_mode", "synchronized_event")
    room_id = highlight.get("room_id")
    count_column = "total_comment_count" if mode == "synchronized_event" else "comment_count"
    threshold_column = "total_threshold" if mode == "synchronized_event" else f"{room_id}_threshold"
    rows = []
    for chunk in highlight.get("chunks", []):
        threshold = chunk.get(threshold_column)
        threshold_valid = pd.notna(threshold) and float(threshold) > 0
        count = int(chunk.get(count_column, 0))
        rows.append(
            {
                "Monitor Chunk": int(chunk.get("monitor_chunk_id", chunk.get("chunk_id", 0))),
                "Wall Time JST": chunk.get("wall_time_jst") or "unavailable",
                "VOD Time": chunk.get("live_time_formatted") or "unavailable",
                "Comment Count": count,
                "Threshold": float(threshold) if threshold_valid else None,
                "Active Rooms": int(chunk.get("active_room_count", 1)),
                "Status": "Spike" if threshold_valid and count > float(threshold) else "Included",
            }
        )
    return pd.DataFrame(rows)


def highlight_room_reaction_table(
    highlight: dict, selected_rooms: list[str], display_names: dict[str, str]
) -> pd.DataFrame:
    """Summarize every room's contribution at and around the peak."""
    chunks = highlight.get("chunks", [])
    peak_chunk = highlight.get("peak_chunk")
    peak = next(
        (chunk for chunk in chunks if int(chunk.get("chunk_id", -1)) == int(peak_chunk)),
        chunks[0] if chunks else {},
    )
    rooms = (
        selected_rooms
        if highlight.get("detection_mode") == "synchronized_event"
        else [highlight.get("room_id")]
    )
    rows = []
    for room in [item for item in rooms if item]:
        values = [int(chunk.get(room, chunk.get("comment_count", 0))) for chunk in chunks]
        threshold = peak.get(f"{room}_threshold")
        valid_threshold = pd.notna(threshold) and float(threshold) > 0
        count_at_peak = int(peak.get(room, peak.get("comment_count", 0)))
        rows.append(
            {
                "Room": display_names.get(room, room),
                "Comment Count at Peak": count_at_peak,
                "Max in Highlight": max(values) if values else 0,
                "Threshold": float(threshold) if valid_threshold else None,
                "Spike Detected": "Yes"
                if valid_threshold and count_at_peak > float(threshold)
                else "No",
            }
        )
    return pd.DataFrame(rows)


def render_highlight_card(
    highlight: dict,
    selected_rooms: list[str],
    display_names: dict[str, str],
) -> None:
    """Render one product-style current-result card with defensive defaults."""
    room_name = (
        "Multiple rooms"
        if highlight.get("room_id") == "multiple_rooms"
        else display_names.get(
            highlight.get("room_id"), highlight.get("room_id", "Unknown room")
        )
    )
    highlight_name = str(highlight.get("highlight_id", "highlight")).replace(
        "highlight_", "Highlight "
    ).title()
    duration = max(
        0,
        int(highlight.get("monitor_end_elapsed_seconds", 0) or 0)
        - int(highlight.get("monitor_start_elapsed_seconds", 0) or 0),
    )
    peak_count = int(
        highlight.get(
            "max_total_comment_count", highlight.get("max_comment_count", 0)
        )
        or 0
    )
    threshold = highlight.get("threshold_at_peak")
    threshold_text = (
        f"{float(threshold):.2f}" if pd.notna(threshold) and threshold is not None else "unavailable"
    )
    active_rooms = int(
        highlight.get("peak_active_room_count", highlight.get("active_room_count", 1))
        or 1
    )
    with st.container(border=True):
        st.markdown(f"### {highlight_name}")
        st.caption(
            f"{highlight.get('detection_mode', 'unknown')} · {room_name} · "
            f"{highlight.get('detected_reason', 'Comment spike detected.')}"
        )
        first = st.columns(4)
        first[0].metric(
            "Start Time",
            highlight.get("live_start_time_formatted")
            or highlight.get("monitor_start_time_formatted", "unavailable"),
        )
        first[1].metric(
            "End Time",
            highlight.get("live_end_time_formatted")
            or highlight.get("monitor_end_time_formatted", "unavailable"),
        )
        first[2].metric("Duration", f"{duration}s")
        first[3].metric("Saved Status", "Detected")
        second = st.columns(4)
        second[0].metric(
            "Chunk Range",
            f"{highlight.get('monitor_start_chunk', highlight.get('start_chunk', '?'))} - "
            f"{highlight.get('monitor_end_chunk', highlight.get('end_chunk', '?'))}",
        )
        second[1].metric("Peak Chunk", highlight.get("peak_chunk", "unavailable"))
        second[2].metric("Peak Comments", peak_count)
        second[3].metric("Threshold / Active Rooms", f"{threshold_text} / {active_rooms}")
        jst_start = highlight.get("highlight_start_wall_time_jst") or "unavailable"
        jst_end = highlight.get("highlight_end_wall_time_jst") or "unavailable"
        st.caption(f"Wall Time JST: {jst_start} - {jst_end}")

        with st.expander("Details"):
            st.markdown("#### Included chunks")
            chunks = highlight_chunk_detail_table(highlight)
            if chunks.empty:
                st.info("Chunk details are unavailable for this highlight.")
            else:
                st.dataframe(chunks, width="stretch", hide_index=True)
            st.markdown("#### Per-room reaction")
            reactions = highlight_room_reaction_table(
                highlight, selected_rooms, display_names
            )
            if reactions.empty:
                st.info("Per-room reaction data is unavailable.")
            else:
                st.dataframe(reactions, width="stretch", hide_index=True)
            vod_start = highlight.get("youtube_vod_url_at_start")
            vod_end = highlight.get("youtube_vod_url_at_end")
            if vod_start or vod_end:
                links = st.columns(2)
                if vod_start:
                    links[0].link_button("Open VOD at highlight start", vod_start)
                if vod_end:
                    links[1].link_button("Open VOD at highlight end", vod_end)
            else:
                st.info("VOD link unavailable because actualStartTime is unavailable.")


def render_highlight_list(result: dict) -> None:
    """Render a timeline summary followed by detailed highlight cards."""
    highlights = result.get("highlights", [])
    display_names = room_display_names_for(result)
    if not highlights:
        st.info(
            "No highlights detected yet.\n\n"
            "Try Demo Mode or adjust the threshold settings."
        )
        return

    st.markdown("#### Highlight timeline")
    st.dataframe(
        highlight_summary_table(highlights, display_names),
        width="stretch",
        hide_index=True,
    )
    for highlight in highlights:
        render_highlight_card(
            highlight, result.get("params", {}).get("selected_rooms", []), display_names
        )


def render_room_status_cards(result: dict, youtube_video_id: str | None = None) -> None:
    """Show the latest state of every monitored room."""
    st.subheader("Room Status Overview")
    status_labels = {
        "GREEN": "🟢 Normal",
        "YELLOW": "🟡 Near threshold",
        "RED": "🔴 Spike",
        "WARMUP": "⚪ Learning / Warm-up",
    }
    statuses = result.get("room_statuses", [])
    display_names = room_display_names_for(result)
    timeline = result.get("timeline", pd.DataFrame())
    for offset in range(0, len(statuses), 2):
        columns = st.columns(2)
        for column, status in zip(columns, statuses[offset : offset + 2]):
            threshold = status["current_threshold"]
            rolling_mean = status["rolling_mean"]
            threshold_text = f"{threshold:.2f}" if threshold is not None else "Learning"
            mean_text = f"{rolling_mean:.2f}" if rolling_mean is not None else "Learning"
            room_id = status["room_id"]
            messages = int(timeline[room_id].sum()) if room_id in timeline else 0
            with column:
                with st.container(border=True):
                    st.markdown(
                        f"#### {display_names.get(room_id, room_id)}  "
                        f"{status_labels[status['status']]}"
                    )
                    top = st.columns(2)
                    top[0].metric("Current Count", status["current_comment_count"])
                    top[1].metric("Threshold", threshold_text)
                    times = st.columns(2)
                    times[0].metric("Live Time", status["live_time_formatted"])
                    times[1].metric("Monitor Time", status["monitor_time_formatted"])
                    bottom = st.columns(2)
                    bottom[0].metric("Messages", messages)
                    bottom[1].metric(
                        "Recording", "Yes" if status["is_recording"] else "No"
                    )
                    with st.expander("Details"):
                        st.write(f"Internal room ID: `{room_id}`")
                        st.write(f"Monitor chunk ID: {status['monitor_chunk_id']}")
                        st.write(
                            f"Monitor elapsed seconds: {status['monitor_elapsed_seconds']}"
                        )
                        st.write(
                            "Live elapsed seconds: "
                            + (
                                str(status["live_elapsed_seconds"])
                                if status["live_elapsed_seconds"] is not None
                                else "unavailable"
                            )
                        )
                        st.write(f"Wall time JST: {status['wall_time_jst'] or 'unavailable'}")
                        st.write(f"Window mean: {mean_text}")


def save_result_and_session(result: dict, live_title: str) -> tuple[list, object]:
    """Save the latest result view and an immutable history session."""
    saved_files = save_highlight_results(result, RESULTS_DIR)
    session_path = save_monitoring_session(result, live_title)
    return saved_files, session_path


def render_dashboard_header(
    data_source: str, detection_mode: str, global_status: str
) -> None:
    """Render compact context badges beneath the product title."""
    st.markdown(
        f"""
        <div class="dashboard-header">
          <div class="dashboard-pills">
            <span class="dashboard-pill">Source: {data_source}</span>
            <span class="dashboard-pill">{MODE_DISPLAY.get(detection_mode, detection_mode)}</span>
            <span class="dashboard-pill">{global_status}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_settings_about() -> None:
    """Explain the prototype without adding another workflow."""
    st.subheader("About this project")
    st.write(
        "Danmaku Highlight Recorder detects synchronized or independent live-comment "
        "spikes across multiple rooms. Demo Mode is the recommended way to explore "
        "the dashboard without credentials."
    )
    st.markdown("#### Limitations")
    st.write(
        "This prototype saves comment statistics and detected time ranges only. "
        "It does not download, record, cut or merge live video. Real YouTube "
        "monitoring requires the user's own official YouTube Data API key."
    )
    st.markdown("#### Future work")
    st.write(
        "Potential later stages include time-alignment research, more robust anomaly "
        "models and optional video-segment export as a separate subsystem."
    )


def history_highlights_from_session(session: dict) -> list[dict]:
    """Rebuild display-only highlight objects from new or legacy session files."""
    summary = session.get("summary", pd.DataFrame())
    curve = session.get("curve", pd.DataFrame())
    params = session.get("params", {}) or {}
    if summary.empty:
        return []

    def clean(value, fallback=None):
        return fallback if value is None or pd.isna(value) else value

    normalized_curve = {
        "room_id",
        "monitor_chunk_id",
        "comment_count",
    }.issubset(curve.columns)
    highlights = []
    for index, row in summary.iterrows():
        start_chunk = int(
            clean(row.get("monitor_start_chunk"), clean(row.get("start_chunk"), 0))
        )
        end_chunk = int(
            clean(row.get("monitor_end_chunk"), clean(row.get("end_chunk"), start_chunk))
        )
        room_id = str(clean(row.get("room_id"), "multiple_rooms"))
        detection_mode = str(clean(row.get("detection_mode"), "synchronized_event"))
        chunks = []
        if normalized_curve:
            included = curve[
                (curve["monitor_chunk_id"] >= start_chunk)
                & (curve["monitor_chunk_id"] <= end_chunk)
            ]
            for chunk_id, chunk_rows in included.groupby("monitor_chunk_id", sort=True):
                chunk = {
                    "chunk_id": int(chunk_id),
                    "monitor_chunk_id": int(chunk_id),
                    "wall_time_jst": clean(
                        chunk_rows.get("chunk_start_wall_time_jst", pd.Series()).iloc[0]
                        if "chunk_start_wall_time_jst" in chunk_rows
                        else None,
                        "unavailable",
                    ),
                    "live_time_formatted": clean(
                        chunk_rows.get("live_time", pd.Series()).iloc[0]
                        if "live_time" in chunk_rows
                        else None,
                        "unavailable",
                    ),
                    "monitor_time_formatted": clean(
                        chunk_rows.get("monitor_time", pd.Series()).iloc[0]
                        if "monitor_time" in chunk_rows
                        else None,
                        "unavailable",
                    ),
                    "total_comment_count": int(chunk_rows["comment_count"].sum()),
                }
                active_rooms = 0
                for _, room_row in chunk_rows.iterrows():
                    current_room = str(room_row.get("room_id", "unknown"))
                    count = int(clean(room_row.get("comment_count"), 0))
                    threshold = clean(room_row.get("threshold"))
                    chunk[current_room] = count
                    chunk[f"{current_room}_threshold"] = threshold
                    if threshold is not None and float(threshold) > 0 and count > float(threshold):
                        active_rooms += 1
                chunk["active_room_count"] = active_rooms
                chunk["total_threshold"] = clean(row.get("threshold_at_peak"))
                if detection_mode == "independent_room":
                    chunk["comment_count"] = int(chunk.get(room_id, 0))
                chunks.append(chunk)
        elif "chunk_id" in curve:
            chunks = curve[
                (curve["chunk_id"] >= start_chunk) & (curve["chunk_id"] <= end_chunk)
            ].to_dict(orient="records")

        duration = int(
            clean(
                row.get("duration_seconds"),
                max(0, end_chunk - start_chunk + 1)
                * int(params.get("chunk_duration_seconds", 0)),
            )
        )
        monitor_start_seconds = int(clean(row.get("monitor_start_elapsed_seconds"), 0))
        highlights.append(
            {
                "highlight_id": clean(row.get("highlight_id"), f"highlight_{index + 1:03d}"),
                "detection_mode": detection_mode,
                "room_id": room_id,
                "detected_reason": clean(
                    row.get("detected_reason"), "Comment spike detected."
                ),
                "start_chunk": start_chunk,
                "end_chunk": end_chunk,
                "monitor_start_chunk": start_chunk,
                "monitor_end_chunk": end_chunk,
                "monitor_start_elapsed_seconds": monitor_start_seconds,
                "monitor_end_elapsed_seconds": monitor_start_seconds + duration,
                "monitor_start_time_formatted": clean(
                    row.get("monitor_start_time_formatted"),
                    clean(row.get("start_time_display"), "unavailable"),
                ),
                "monitor_end_time_formatted": clean(
                    row.get("monitor_end_time_formatted"),
                    clean(row.get("end_time_display"), "unavailable"),
                ),
                "live_start_time_formatted": clean(
                    row.get("live_start_time_formatted"),
                    clean(row.get("vod_start_time"), "unavailable"),
                ),
                "live_end_time_formatted": clean(
                    row.get("live_end_time_formatted"),
                    clean(row.get("vod_end_time"), "unavailable"),
                ),
                "highlight_start_wall_time_jst": clean(
                    row.get("highlight_start_wall_time_jst")
                ),
                "highlight_end_wall_time_jst": clean(
                    row.get("highlight_end_wall_time_jst")
                ),
                "peak_chunk": int(clean(row.get("peak_chunk"), start_chunk)),
                "max_comment_count": int(
                    clean(
                        row.get("peak_comment_count"),
                        clean(row.get("max_comment_count"), 0),
                    )
                ),
                "max_total_comment_count": int(
                    clean(
                        row.get("peak_comment_count"),
                        clean(row.get("max_comment_count"), 0),
                    )
                ),
                "threshold_at_peak": clean(row.get("threshold_at_peak")),
                "active_room_count": int(clean(row.get("active_room_count"), 1)),
                "peak_active_room_count": int(clean(row.get("active_room_count"), 1)),
                "youtube_vod_url_at_start": clean(row.get("youtube_vod_url_at_start")),
                "youtube_vod_url_at_end": clean(row.get("youtube_vod_url_at_end")),
                "chunks": chunks,
            }
        )
    return highlights


def render_history_section() -> None:
    """Display previously saved monitoring sessions from disk."""
    st.divider()
    st.subheader("Monitoring History")
    sessions = list_monitoring_sessions()
    if not sessions:
        st.info("No monitoring history yet. Save Results to create the first session.")
        return

    labels = {}
    for item in sessions:
        created_at = pd.to_datetime(item.get("created_at"), errors="coerce")
        created_label = (
            created_at.strftime("%Y-%m-%d %H:%M")
            if pd.notna(created_at)
            else str(item.get("created_at", "Unknown time"))[:16]
        )
        room_count = item.get("total_rooms", len(item.get("selected_rooms", [])))
        label = (
            f"{created_label} | {item.get('data_source', 'Unknown')} | "
            f"{item.get('detection_mode', 'unknown')} | rooms: {room_count} | "
            f"highlights: {item.get('highlight_count', 0)}"
        )
        labels[label] = item
    selected_label = st.selectbox("Saved session", list(labels), key="history_session")
    selected = labels[selected_label]
    session = load_monitoring_session(selected["session_path"])
    meta = session["meta"]

    st.markdown("#### Session Summary")
    meta_a, meta_b, meta_c, meta_d, meta_e = st.columns(5)
    meta_a.metric("Data Source", meta.get("data_source", "Unknown"))
    meta_b.metric("Detection Mode", meta.get("detection_mode", "unknown"))
    meta_c.metric(
        "Rooms", meta.get("total_rooms", len(meta.get("selected_rooms", [])))
    )
    meta_d.metric("Total Messages", meta.get("total_messages", 0))
    meta_e.metric("Highlights", meta.get("highlight_count", 0))
    detail_a, detail_b, detail_c, detail_d = st.columns(4)
    detail_a.metric("Total API Polls", meta.get("total_api_polls", 0))
    detail_b.metric("Warm-up Chunks", meta.get("warmup_chunks", "unavailable"))
    detail_c.metric("Rolling Window", f"{meta.get('rolling_window_minutes', 'unavailable')} min")
    detail_d.metric(
        "Threshold Mode", meta.get("threshold_calculation_mode", "unavailable")
    )
    st.caption(
        f"Created at: {meta.get('created_at', 'unavailable')} · "
        f"{meta.get('live_title', 'Untitled monitoring session')}"
    )
    if meta.get("demo_progress"):
        st.caption(f"Demo progress: {meta['demo_progress']}")

    historical_highlights = history_highlights_from_session(session)
    if not historical_highlights:
        st.info("No highlights detected in this session.")
    else:
        display_names = session.get("params", {}).get("room_display_names", {}) or {}
        selected_rooms = session.get("params", {}).get("selected_rooms", []) or []
        st.markdown("#### Highlights")
        st.dataframe(
            highlight_summary_table(historical_highlights, display_names),
            width="stretch",
            hide_index=True,
        )
        for highlight in historical_highlights:
            render_highlight_card(highlight, selected_rooms, display_names)

    curve = session["curve"]
    history_names = session["params"].get("room_display_names", {}) or {}
    figure = go.Figure()
    if curve.empty:
        st.info("Comment curve data is unavailable for this session.")
        return
    normalized_curve = {"room_id", "monitor_chunk_id", "comment_count"}.issubset(
        curve.columns
    )
    if normalized_curve:
        for room_id, room_curve in curve.groupby("room_id", sort=False):
            display_name = (
                room_curve["display_name"].iloc[0]
                if "display_name" in room_curve
                else history_names.get(room_id, room_id)
            )
            figure.add_trace(go.Scatter(
                x=room_curve["monitor_chunk_id"],
                y=room_curve["comment_count"],
                name=display_name,
                mode="lines+markers",
            ))
            if "threshold" in room_curve and room_curve["threshold"].notna().any():
                figure.add_trace(go.Scatter(
                    x=room_curve["monitor_chunk_id"],
                    y=room_curve["threshold"],
                    name=f"{display_name} threshold",
                    mode="lines",
                    line=dict(dash="dash"),
                    opacity=0.65,
                ))
    elif "total_comment_count" in curve and "total_threshold" in curve:
        figure.add_trace(go.Scatter(
            x=curve["chunk_id"], y=curve["total_comment_count"],
            name="Comments", mode="lines", line=dict(color="#1677a6", width=2.5)
        ))
        figure.add_trace(go.Scatter(
            x=curve["chunk_id"], y=curve["total_threshold"],
            name="Threshold", mode="lines", line=dict(color="#d64545", dash="dash")
        ))
    else:
        rooms = session["params"].get("selected_rooms", [])
        for room in rooms:
            if room in curve:
                figure.add_trace(go.Scatter(
                    x=curve["chunk_id"], y=curve[room], mode="lines",
                    name=history_names.get(room, room)
                ))
            threshold_column = f"{room}_threshold"
            if threshold_column in curve:
                figure.add_trace(go.Scatter(
                    x=curve["chunk_id"], y=curve[threshold_column], mode="lines",
                    name=f"{history_names.get(room, room)} threshold",
                    line=dict(dash="dash"), opacity=0.65,
                ))
    style_plotly_figure(
        figure,
        "Saved comment curve",
        "Comments",
        "Monitor Chunk ID" if normalized_curve else "Chunk ID",
    )
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})


def parse_youtube_rooms_input(text: str) -> dict[str, dict[str, str]]:
    """Parse readable room names without exposing them as internal IDs."""
    rooms = {}
    errors = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",", maxsplit=1)]
        if len(parts) == 1:
            display_name = f"Room {len(rooms) + 1}"
            video_value = parts[0]
        else:
            display_name, video_value = parts
            display_name = display_name or f"Room {len(rooms) + 1}"
        try:
            video_id = parse_youtube_video_id(video_value)
        except ValueError:
            errors.append(f"line {line_number}: invalid YouTube video ID or URL")
            continue
        room_id = f"youtube_{video_id}"
        if room_id in rooms:
            errors.append(f"line {line_number}: duplicate YouTube video '{video_id}'")
            continue
        rooms[room_id] = {
            "display_name": display_name,
            "video_id": video_id,
        }
    if errors:
        raise ValueError("; ".join(errors))
    return rooms


def render_youtube_player(video_id: str) -> None:
    """Render a responsive 16:9 player or a matching placeholder."""
    if not video_id:
        st.markdown(
            '<div class="video-placeholder">Video preview is not available.</div>',
            unsafe_allow_html=True,
        )
        return
    try:
        embed_url = (
            f"https://www.youtube.com/embed/{video_id}?playsinline=1&mute=1"
        )
        st.iframe(embed_url, width="stretch", height="content")
    except Exception:
        st.info("Video preview is not available.")


def new_youtube_room_state(
    room_id: str, video_id: str, display_name: str
) -> dict:
    """Create the independent mutable state for one monitored room."""
    return {
        "room_id": room_id,
        "display_name": display_name,
        "video_id": video_id,
        "live_chat_id": None,
        "next_page_token": None,
        "messages": [],
        "seen_message_ids": set(),
        "monitor_started_at": None,
        "monitor_started_at_utc": None,
        "title": video_id,
        "channel_title": "Not connected",
        "actual_start_time": None,
        "youtube_actual_start_time_utc": None,
        "scheduled_start_time": None,
        "api_polls": 0,
        "last_poll": None,
        "polling_interval_millis": 5000,
        "next_poll_at": 0.0,
        "running": False,
        "last_error": None,
        "observed_chunk_count": 0,
        "chunk_counts": [],
        "chunk_records": [],
        "current_monitor_chunk_id": 0,
        "threshold": None,
        "window_mean": None,
        "status": "Idle",
        "recording": False,
        "warmup_finished": False,
    }


def sync_youtube_rooms(
    configured_rooms: dict[str, dict[str, str]]
) -> dict[str, dict]:
    """Apply edited room input while preserving active state for unchanged rooms."""
    existing = st.session_state.setdefault("youtube_rooms", {})
    synced = {}
    for room_id, config in configured_rooms.items():
        video_id = config["video_id"]
        display_name = config["display_name"]
        current = existing.get(room_id)
        if current and current.get("video_id") == video_id:
            current["display_name"] = display_name
            synced[room_id] = current
        else:
            synced[room_id] = new_youtube_room_state(
                room_id, video_id, display_name
            )
    st.session_state["youtube_rooms"] = synced
    return synced


def elapsed_seconds_since(timestamp_value: str | None) -> int | None:
    """Return a non-negative UTC elapsed duration for live UI clocks."""
    timestamp = pd.to_datetime(timestamp_value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return None
    return max(0, int((pd.Timestamp.now(tz="UTC") - timestamp).total_seconds()))


def youtube_room_clock_values(room_state: dict) -> tuple[str, str]:
    """Calculate clocks from persistent start timestamps on every UI rerun."""
    monitor_started_at = room_state.get("monitor_started_at_utc") or room_state.get(
        "monitor_started_at"
    )
    actual_start_time = room_state.get(
        "youtube_actual_start_time_utc"
    ) or room_state.get("actual_start_time")
    monitor_seconds = elapsed_seconds_since(monitor_started_at)
    live_seconds = elapsed_seconds_since(actual_start_time)
    return (
        format_elapsed_time(live_seconds),
        format_elapsed_time(monitor_seconds if monitor_seconds is not None else 0),
    )


def request_youtube_room_action(action: str, room_id: str | None = None) -> None:
    """Store a control action for the next normal Streamlit rerun."""
    st.session_state["youtube_room_action"] = (action, room_id)


def combine_youtube_room_data(
    rooms: dict[str, dict], chunk_duration_seconds: int
) -> pd.DataFrame:
    """Convert all started rooms to one aligned normalized DataFrame."""
    frames = []
    observed_at = datetime.now(timezone.utc)
    for room_id, room_state in rooms.items():
        frame = room_state_to_chunk_dataframe(
            room_id, room_state, chunk_duration_seconds, now=observed_at
        )
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(
            columns=["chunk_id", "start_time", "end_time", "room_id", "comment_count"]
        )
    return pd.concat(frames, ignore_index=True).sort_values(
        ["chunk_id", "room_id"]
    )


def sync_youtube_detection_state(
    rooms: dict[str, dict], result: dict | None
) -> None:
    """Write freshly calculated baseline and status values into each room state."""
    status_map = {
        item["room_id"]: item for item in (result or {}).get("room_statuses", [])
    }
    for room_id, room_state in rooms.items():
        status = status_map.get(room_id)
        if status is None:
            room_state.update(
                {
                    "observed_chunk_count": 0,
                    "chunk_counts": [],
                    "threshold": None,
                    "window_mean": None,
                    "status": "Idle" if not room_state.get("running") else "Learning",
                    "recording": False,
                    "warmup_finished": False,
                }
            )
            continue
        room_state.update(
            {
                "observed_chunk_count": int(status["observed_chunk_count"]),
                "chunk_counts": list(status["chunk_counts"]),
                "threshold": status["threshold"],
                "window_mean": status["window_mean"],
                "status": (
                    "Idle"
                    if not room_state.get("running")
                    else "Learning"
                    if not status["warmup_finished"]
                    else "Recording"
                    if status["recording"]
                    else "Spike"
                    if status["status"] == "RED"
                    else "Near threshold"
                    if status["status"] == "YELLOW"
                    else "Normal"
                ),
                "recording": bool(
                    room_state.get("running") and status["recording"]
                ),
                "warmup_finished": bool(status["warmup_finished"]),
            }
        )


def render_overall_summary(
    rooms: dict[str, dict], result: dict | None, detection_mode: str
) -> None:
    """Show the global monitoring state before individual room cards."""
    statuses = (result or {}).get("room_statuses", [])
    running_rooms = [room for room in rooms.values() if room.get("running")]
    if not running_rooms:
        global_status = "⚪ Idle"
    elif any(item.get("is_recording") or item.get("status") == "RED" for item in statuses):
        global_status = "🔴 Active"
    elif any(item.get("status") == "YELLOW" for item in statuses):
        global_status = "🟡 Watching"
    elif not statuses or any(item.get("status") == "WARMUP" for item in statuses):
        global_status = "⚪ Learning"
    else:
        global_status = "🟢 Normal"

    st.subheader("Overall Summary")
    first_row = st.columns(6)
    first_row[0].metric("Total rooms", len(rooms))
    first_row[1].metric(
        "Running rooms", sum(bool(room.get("running")) for room in rooms.values())
    )
    first_row[2].metric(
        "Messages collected", sum(len(room.get("messages", [])) for room in rooms.values())
    )
    first_row[3].metric(
        "API polls", sum(int(room.get("api_polls", 0)) for room in rooms.values())
    )
    first_row[4].metric("Highlights", len((result or {}).get("highlights", [])))
    first_row[5].metric("Global status", global_status)


def render_youtube_room_cards(
    rooms: dict[str, dict],
    result: dict | None,
    detection_mode: str,
    threshold_calculation_mode: str,
    warmup_chunks: int,
) -> None:
    """Render a clean two-column dashboard card for every configured room."""
    render_overall_summary(rooms, result, detection_mode)
    st.subheader("Room Status Overview")
    status_map = {
        item["room_id"]: item for item in (result or {}).get("room_statuses", [])
    }
    labels = {
        "IDLE": "⚪ Idle",
        "GREEN": "🟢 Normal",
        "YELLOW": "🟡 Near threshold",
        "RED": "🔴 Spike",
        "WARMUP": "⚪ Learning / Warm-up",
    }
    room_items = list(rooms.items())
    for offset in range(0, len(room_items), 2):
        columns = st.columns(2)
        for column, (room_id, room_state) in zip(
            columns, room_items[offset : offset + 2]
        ):
            status = status_map.get(room_id, {})
            with column:
                with st.container(border=True):
                    recording = bool(
                        room_state.get("running") and status.get("is_recording")
                    )
                    if not room_state.get("running"):
                        effective_status = "IDLE"
                    elif not status or status.get("status") == "WARMUP":
                        effective_status = "WARMUP"
                    elif recording:
                        effective_status = "RECORDING"
                    else:
                        effective_status = status.get("status", "WARMUP")
                    status_name = (
                        "🔴 Recording"
                        if effective_status == "RECORDING"
                        else labels.get(effective_status, "⚪ Learning / Warm-up")
                    )
                    st.markdown(
                        f"#### {room_state['display_name']}  {status_name}",
                    )
                    st.caption(room_state.get("title") or "Waiting for live title")
                    render_youtube_player(room_state["video_id"])
                    threshold = status.get("current_threshold")
                    threshold_label = (
                        "Learning baseline..."
                        if effective_status == "WARMUP"
                        else "Not monitoring"
                        if effective_status == "IDLE"
                        else f"{threshold:.2f}"
                        if threshold is not None
                        else "unavailable"
                    )
                    live_time, monitor_time = youtube_room_clock_values(room_state)
                    live_elapsed_now = elapsed_seconds_since(
                        room_state.get("youtube_actual_start_time_utc")
                        or room_state.get("actual_start_time")
                    )
                    monitor_elapsed_now = elapsed_seconds_since(
                        room_state.get("monitor_started_at_utc")
                        or room_state.get("monitor_started_at")
                    )
                    primary = st.columns(2)
                    primary[0].metric(
                        "Current Count", status.get("current_comment_count", 0)
                    )
                    primary[1].metric("Threshold", threshold_label)
                    times = st.columns(2)
                    times[0].metric(
                        "Live Time", live_time
                    )
                    times[1].metric(
                        "Monitor Time", monitor_time,
                    )
                    secondary = st.columns(2)
                    secondary[0].metric("Messages", len(room_state["messages"]))
                    secondary[1].metric("Recording", "Yes" if recording else "No")
                    observed_chunks = int(
                        status.get(
                            "observed_chunk_count",
                            room_state.get("observed_chunk_count", 0),
                        )
                    )
                    if effective_status == "WARMUP":
                        st.caption(
                            f"Warm-up: {min(observed_chunks, warmup_chunks)} / "
                            f"{warmup_chunks} chunks"
                        )
                    elif effective_status != "IDLE":
                        st.caption("Baseline ready")
                    if room_state.get("last_error"):
                        st.error(room_state["last_error"])
                    action_left, action_right = st.columns(2)
                    action_left.link_button(
                        "Open YouTube live",
                        f"https://www.youtube.com/watch?v={room_state['video_id']}",
                        width="stretch",
                    )
                    if room_state["running"]:
                        action_right.button(
                            "Stop room", key=f"stop_{room_id}", width="stretch",
                            on_click=request_youtube_room_action,
                            args=("stop_room", room_id),
                        )
                    else:
                        action_right.button(
                            "Start room", key=f"start_{room_id}", type="primary",
                            width="stretch", on_click=request_youtube_room_action,
                            args=("start_room", room_id),
                        )
                    with st.expander("Details"):
                        st.write(f"Video ID: `{room_state['video_id']}`")
                        st.write(f"Internal room ID: `{room_id}`")
                        st.write(f"Live title: {room_state.get('title') or 'unavailable'}")
                        st.write(
                            f"Channel title: {room_state.get('channel_title') or 'unavailable'}"
                        )
                        st.write(
                            "Live chat ID: "
                            + ("Available" if room_state.get("live_chat_id") else "Not available")
                        )
                        st.write(
                            f"Monitor chunk ID: {status.get('monitor_chunk_id', 'unavailable')}"
                        )
                        st.write(
                            "Monitor elapsed seconds: "
                            + str(
                                monitor_elapsed_now
                                if monitor_elapsed_now is not None
                                else 0
                            )
                        )
                        st.write(
                            "Live elapsed seconds: "
                            + str(
                                live_elapsed_now
                                if live_elapsed_now is not None
                                else "unavailable"
                            )
                        )
                        st.write(
                            f"Wall time JST: {status.get('wall_time_jst') or 'unavailable'}"
                        )
                        st.write(
                            "YouTube actual start time UTC: "
                            + str(
                                room_state.get("youtube_actual_start_time_utc")
                                or room_state.get("actual_start_time")
                                or "unavailable"
                            )
                        )
                        vod_url = status.get("youtube_vod_url_at_time")
                        st.write(f"YouTube VOD URL at time: {vod_url or 'unavailable'}")
                        if vod_url:
                            st.link_button("Open VOD at this time", vod_url)
                        st.write(f"API polls: {room_state['api_polls']}")
                        st.write(f"Last poll: {room_state['last_poll'] or 'Not yet'}")
                        rolling_mean = status.get("rolling_mean")
                        st.write(
                            "Window mean: "
                            + (f"{rolling_mean:.2f}" if rolling_mean is not None else "Learning")
                        )
                        st.write(f"Threshold mode: {threshold_calculation_mode}")
                        st.write(f"Running: {'Yes' if room_state['running'] else 'No'}")


def render_youtube_monitor(
    configured_rooms: dict[str, dict[str, str]],
    api_key: str,
    detection_mode: str,
    chunk_duration_seconds: int,
    warmup_chunks: int,
    threshold_calculation_mode: str,
    rolling_window_minutes: float,
    pre_highlight_seconds: int,
    post_highlight_seconds: int,
    std_multiplier: float,
    min_active_rooms: int,
) -> None:
    """Control and analyze multiple independent YouTube room monitors."""
    previous_result = st.session_state.get("detection_result")
    previous_statuses = (previous_result or {}).get("room_statuses", [])
    youtube_global_status = (
        "🔴 Active"
        if any(item.get("is_recording") or item.get("status") == "RED" for item in previous_statuses)
        else "🟡 Watching"
        if any(item.get("status") == "YELLOW" for item in previous_statuses)
        else "🟢 Ready"
    )
    render_dashboard_header("YouTube Live Chat API", detection_mode, youtube_global_status)
    monitor_tab, charts_tab, highlights_tab, history_tab, about_tab = st.tabs(
        ["Monitor", "Charts", "Highlights", "History", "Settings / About"]
    )
    if not configured_rooms:
        with monitor_tab:
            st.info("Add at least one YouTube room to begin monitoring.")
        with charts_tab:
            st.info("Not enough chunks observed yet.")
        with highlights_tab:
            st.info("No monitoring result is available yet.")
        with history_tab:
            render_history_section()
        with about_tab:
            render_settings_about()
        return
    rooms = sync_youtube_rooms(configured_rooms)
    st.sidebar.button(
        "Clear Session", key="youtube_clear_sidebar", width="stretch",
        on_click=request_youtube_room_action, args=("clear", None),
    )
    with monitor_tab:
        control_a, control_b, control_c, control_d = st.columns(4)
        control_a.button(
            "Start All", type="primary", width="stretch",
            on_click=request_youtube_room_action, args=("start_all", None)
        )
        control_b.button(
            "Stop All", width="stretch",
            on_click=request_youtube_room_action, args=("stop_all", None)
        )
        control_c.button(
            "Poll Once", width="stretch",
            on_click=request_youtube_room_action, args=("poll", None)
        )
        control_d.button(
            "Clear Session", width="stretch",
            on_click=request_youtube_room_action, args=("clear", None)
        )
        monitor_notice = st.container()

    action, target_room = st.session_state.pop(
        "youtube_room_action", (None, None)
    )
    if action == "clear":
        st.session_state["youtube_rooms"] = {
            room_id: new_youtube_room_state(
                room_id, config["video_id"], config["display_name"]
            )
            for room_id, config in configured_rooms.items()
        }
        st.session_state.pop("detection_result", None)
        rooms = st.session_state["youtube_rooms"]
    elif action in {"start_all", "start_room"}:
        if not api_key:
            monitor_notice.warning(
                "YouTube monitoring requires your own YouTube Data API key. "
                "Use Demo Mode to try the dashboard without API keys."
            )
        else:
            targets = rooms if action == "start_all" else {target_room: rooms[target_room]}
            for room_id, room_state in targets.items():
                if not (
                    room_state.get("monitor_started_at_utc")
                    or room_state.get("monitor_started_at")
                ):
                    started_at = pd.Timestamp.now(tz="UTC").isoformat()
                    room_state["monitor_started_at_utc"] = started_at
                    room_state["monitor_started_at"] = started_at
                    room_state["chunk_records"] = []
                    room_state["chunk_counts"] = []
                    room_state["observed_chunk_count"] = 0
                    room_state["current_monitor_chunk_id"] = 0
                    room_state["threshold"] = None
                    room_state["window_mean"] = None
                    room_state["status"] = "Learning"
                    room_state["recording"] = False
                    room_state["warmup_finished"] = False
                room_state["running"] = True
                room_state["last_error"] = None
                room_state["next_poll_at"] = 0.0
    elif action == "stop_all":
        for room_state in rooms.values():
            room_state["running"] = False
    elif action == "stop_room" and target_room in rooms:
        rooms[target_room]["running"] = False

    if any(room.get("running") for room in rooms.values()):
        st_autorefresh(interval=1000, key="youtube_ui_auto_refresh")

    chunk_observed_at = datetime.now(timezone.utc)
    for room_state in rooms.values():
        if room_state.get("running"):
            ensure_room_chunks_up_to_now(
                room_state, chunk_observed_at, chunk_duration_seconds
            )

    if action in {"poll", "start_all", "start_room"} and api_key:
        now_seconds = time.time()
        targets = rooms if action != "start_room" else {target_room: rooms[target_room]}
        for room_id, room_state in targets.items():
            if not should_poll_youtube_room(action, room_state, now_seconds):
                continue
            try:
                rooms[room_id] = update_youtube_room_state(
                    room_state, api_key, chunk_duration_seconds
                )
            except (ValueError, YouTubeConnectorError) as error:
                room_state["last_error"] = str(error)
                room_state["running"] = False

    live_data = combine_youtube_room_data(rooms, chunk_duration_seconds)
    result = None
    if not live_data.empty:
        room_ids = sorted(live_data["room_id"].unique().tolist())
        room_display_names = {
            room_id: config["display_name"]
            for room_id, config in configured_rooms.items()
        }
        room_video_ids = {
            room_id: config["video_id"]
            for room_id, config in configured_rooms.items()
        }
        room_live_titles = {
            room_id: rooms[room_id].get("title", room_id)
            for room_id in configured_rooms
        }
        room_channel_titles = {
            room_id: rooms[room_id].get("channel_title", "Unknown channel")
            for room_id in configured_rooms
        }
        room_actual_start_times = {
            room_id: rooms[room_id].get("youtube_actual_start_time_utc")
            or rooms[room_id].get("actual_start_time")
            for room_id in configured_rooms
        }
        room_scheduled_start_times = {
            room_id: rooms[room_id].get("scheduled_start_time")
            for room_id in configured_rooms
        }
        room_monitor_started_at_utc = {
            room_id: rooms[room_id].get("monitor_started_at_utc")
            or rooms[room_id].get("monitor_started_at")
            for room_id in configured_rooms
        }
        params = DetectionParams(
            detection_mode=detection_mode,
            data_source="YouTube Live Chat API",
            connector_config_summary={
                "youtube_room_count": len(configured_rooms),
                "youtube_room_ids": list(configured_rooms),
                "video_ids": list(room_video_ids.values()),
                "video_ids_provided": True,
                "api_key_provided": bool(api_key),
                "live_titles": [
                    rooms[room].get("title", room) for room in configured_rooms
                ],
                "room_live_titles": room_live_titles,
                "room_api_polls": {
                    room_id: int(rooms[room_id].get("api_polls", 0))
                    for room_id in configured_rooms
                },
                "total_api_polls": sum(
                    int(rooms[room_id].get("api_polls", 0))
                    for room_id in configured_rooms
                ),
            },
            chunk_duration_seconds=chunk_duration_seconds,
            warmup_chunks=warmup_chunks,
            threshold_calculation_mode=threshold_calculation_mode,
            rolling_window_minutes=rolling_window_minutes,
            pre_highlight_seconds=pre_highlight_seconds,
            post_highlight_seconds=post_highlight_seconds,
            threshold_mode="auto_mean_std",
            std_multiplier=std_multiplier,
            min_active_rooms=min(min_active_rooms, len(room_ids)),
            selected_rooms=room_ids,
            room_display_names=room_display_names,
            room_video_ids=room_video_ids,
            room_live_titles=room_live_titles,
            room_channel_titles=room_channel_titles,
            room_actual_start_times=room_actual_start_times,
            room_scheduled_start_times=room_scheduled_start_times,
            room_monitor_started_at_utc=room_monitor_started_at_utc,
            monitor_started_at_utc=room_monitor_started_at_utc,
            youtube_actual_start_time_utc=room_actual_start_times,
            current_wall_time_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        )
        result = run_detection(live_data, params)
        sync_youtube_detection_state(rooms, result)
        st.session_state["detection_result"] = result
    else:
        sync_youtube_detection_state(rooms, None)

    with monitor_tab:
        render_youtube_room_cards(
            rooms,
            result,
            detection_mode,
            threshold_calculation_mode,
            warmup_chunks,
        )
    if result is None:
        with charts_tab:
            st.info("Not enough chunks observed yet.")
        with highlights_tab:
            st.info("No highlights are available yet.")
        with history_tab:
            render_history_section()
        with about_tab:
            render_settings_about()
        return

    if st.sidebar.button("Save Results", key="youtube_save_sidebar", width="stretch"):
        titles = ", ".join(rooms[room].get("title", room) for room in configured_rooms)
        saved_files, session_path = save_result_and_session(result, titles)
        st.sidebar.success(f"Saved {len(saved_files)} files to {session_path.name}.")

    with monitor_tab:
        st.caption(f"Warm-up: first {warmup_chunks} chunks learn the baseline only.")
    with charts_tab:
        if detection_mode == "synchronized_event":
            st.plotly_chart(
                build_total_chart(result), width="stretch", config={"displaylogo": False}
            )
        st.plotly_chart(
            build_room_chart(result), width="stretch", config={"displaylogo": False}
        )
        st.plotly_chart(
            build_threshold_chart(result), width="stretch", config={"displaylogo": False}
        )
    with highlights_tab:
        st.subheader("Detected highlights")
        render_highlight_list(result)
        if st.button("Save Current YouTube Results", width="stretch"):
            titles = ", ".join(
                rooms[room].get("title", room) for room in configured_rooms
            )
            saved_files, session_path = save_result_and_session(result, titles)
            st.success(
                f"Saved {len(saved_files)} result files and history session "
                f"{session_path.name}."
            )
    with history_tab:
        render_history_section()
    with about_tab:
        render_settings_about()


def render_demo_preview() -> None:
    """Render a 16:9 local placeholder instead of a real video player."""
    st.markdown(
        """
        <div class="video-placeholder" style="flex-direction:column;gap:5px">
          <strong style="font-size:18px;color:#f2f4f7">Demo Preview</strong>
          <span>Simulated live room</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def demo_global_status(result: dict, current_chunk: int, warmup_chunks: int) -> str:
    """Calculate one readable status for the simulated monitoring session."""
    statuses = result.get("room_statuses", [])
    if current_chunk < warmup_chunks or all(
        item.get("status") == "WARMUP" for item in statuses
    ):
        return "⚪ Learning"
    if any(item.get("is_recording") or item.get("status") == "RED" for item in statuses):
        return "🔴 Active"
    if any(item.get("status") == "YELLOW" for item in statuses):
        return "🟡 Watching"
    return "🟢 Normal"


def render_demo_room_cards(
    result: dict, observed_data: pd.DataFrame, running: bool
) -> None:
    """Show simulated room cards using only comments observed so far."""
    st.subheader("Room Status Overview")
    display_names = room_display_names_for(result)
    status_map = {item["room_id"]: item for item in result["room_statuses"]}
    message_totals = (
        observed_data.groupby("room_id")["comment_count"].sum().astype(int).to_dict()
    )
    labels = {
        "GREEN": "🟢 Normal",
        "YELLOW": "🟡 Near threshold",
        "RED": "🔴 Spike",
        "WARMUP": "⚪ Learning / Warm-up",
    }
    room_items = list(result["params"]["selected_rooms"])
    for offset in range(0, len(room_items), 2):
        columns = st.columns(2)
        for column, room_id in zip(columns, room_items[offset : offset + 2]):
            status = status_map[room_id]
            recording = bool(status["is_recording"])
            status_label = (
                "🔴 Recording" if recording else labels.get(status["status"], "⚪ Learning")
            )
            threshold = status["current_threshold"]
            learning = status["status"] == "WARMUP"
            threshold_label = (
                "Learning baseline..."
                if learning
                else f"{threshold:.2f}"
                if threshold is not None
                else "unavailable"
            )
            demo_monitor_seconds = elapsed_seconds_since(
                st.session_state.get("demo_started_at_utc")
            )
            demo_monitor_time = format_elapsed_time(
                demo_monitor_seconds if demo_monitor_seconds is not None else 0
            )
            with column:
                with st.container(border=True):
                    st.markdown(f"#### {display_names[room_id]}  {status_label}")
                    st.caption("Simulated room from sample_danmaku.csv")
                    render_demo_preview()
                    primary = st.columns(2)
                    primary[0].metric("Current Count", status["current_comment_count"])
                    primary[1].metric("Threshold", threshold_label)
                    times = st.columns(2)
                    times[0].metric("Live Time", status["live_time_formatted"])
                    times[1].metric("Monitor Time", demo_monitor_time)
                    secondary = st.columns(2)
                    secondary[0].metric("Messages", message_totals.get(room_id, 0))
                    secondary[1].metric("Recording", "Yes" if recording else "No")
                    with st.expander("Details"):
                        st.write(f"Internal room ID: `{room_id}`")
                        st.write(f"Monitor chunk ID: {status['monitor_chunk_id']}")
                        st.write(
                            f"Monitor elapsed seconds: {status['monitor_elapsed_seconds']}"
                        )
                        st.write(
                            f"Live elapsed seconds: {status['live_elapsed_seconds']}"
                        )
                        st.write("Wall time JST: unavailable (simulated data)")
                        rolling_mean = status.get("rolling_mean")
                        st.write(
                            "Window mean: "
                            + (f"{rolling_mean:.2f}" if rolling_mean is not None else "Learning")
                        )
                        st.write(
                            f"Threshold mode: {result['params']['threshold_calculation_mode']}"
                        )
                        st.write(f"Demo running: {'Yes' if running else 'No'}")


def render_demo_mode(
    source_data: pd.DataFrame,
    detection_mode: str,
    chunk_duration_seconds: int,
    warmup_chunks: int,
    threshold_calculation_mode: str,
    rolling_window_minutes: float,
    pre_highlight_seconds: int,
    post_highlight_seconds: int,
    std_multiplier: float,
    min_active_rooms: int,
) -> None:
    """Simulate causal live monitoring one sample chunk at a time."""
    chunk_ids = sorted(source_data["chunk_id"].unique().tolist())
    total_chunks = len(chunk_ids)
    maximum_chunk = int(chunk_ids[-1])
    st.session_state.setdefault("demo_current_chunk", int(chunk_ids[0]))
    st.session_state.setdefault("demo_running", False)
    previous_demo = st.session_state.get("demo_detection_result")
    initial_status = (
        demo_global_status(
            previous_demo,
            int(st.session_state["demo_current_chunk"]),
            warmup_chunks,
        )
        if previous_demo
        else "⚪ Learning"
    )
    render_dashboard_header("Demo Mode", detection_mode, initial_status)
    monitor_tab, charts_tab, highlights_tab, history_tab, about_tab = st.tabs(
        ["Monitor", "Charts", "Highlights", "History", "Settings / About"]
    )

    step_size = st.sidebar.number_input(
        "Demo step size", min_value=1, max_value=max(1, total_chunks), value=1, step=1
    )
    st.sidebar.caption("Demo Mode uses local sample data and requires no API key.")
    demo_clear_sidebar = st.sidebar.button(
        "Clear Session", key="demo_clear_sidebar", width="stretch"
    )

    with monitor_tab:
        controls = st.columns(4)
        start_clicked = controls[0].button("Start Demo", type="primary", width="stretch")
        pause_clicked = controls[1].button("Pause Demo", width="stretch")
        next_clicked = controls[2].button("Next Chunk", width="stretch")
        reset_clicked = controls[3].button("Reset Demo", width="stretch")
    if start_clicked:
        st.session_state["demo_running"] = True
        st.session_state.setdefault(
            "demo_started_at_utc", pd.Timestamp.now(tz="UTC").isoformat()
        )
    if pause_clicked:
        st.session_state["demo_running"] = False
    if next_clicked:
        st.session_state["demo_current_chunk"] = min(
            maximum_chunk,
            int(st.session_state["demo_current_chunk"]) + int(step_size),
        )
    if reset_clicked or demo_clear_sidebar:
        st.session_state["demo_current_chunk"] = int(chunk_ids[0])
        st.session_state["demo_running"] = False
        st.session_state.pop("demo_detection_result", None)
        st.session_state.pop("demo_started_at_utc", None)

    if st.session_state["demo_running"]:
        st_autorefresh(interval=1000, key="demo_ui_auto_refresh")

    current_chunk = min(maximum_chunk, int(st.session_state["demo_current_chunk"]))
    observed_data = source_data[source_data["chunk_id"] <= current_chunk].copy()
    room_ids = sorted(source_data["room_id"].unique().tolist())
    display_names = {
        room_id: f"Room {index + 1}" for index, room_id in enumerate(room_ids)
    }
    params = DetectionParams(
        detection_mode=detection_mode,
        data_source="Demo Mode",
        connector_config_summary={
            "using_bundled_sample": True,
            "simulated_realtime": True,
        },
        chunk_duration_seconds=chunk_duration_seconds,
        warmup_chunks=warmup_chunks,
        threshold_calculation_mode=threshold_calculation_mode,
        rolling_window_minutes=rolling_window_minutes,
        pre_highlight_seconds=pre_highlight_seconds,
        post_highlight_seconds=post_highlight_seconds,
        threshold_mode="auto_mean_std",
        std_multiplier=std_multiplier,
        min_active_rooms=min(min_active_rooms, len(room_ids)),
        selected_rooms=room_ids,
        room_display_names=display_names,
        room_video_ids={},
        room_live_titles={room_id: "Simulated live room" for room_id in room_ids},
        monitor_started_at_utc={
            room_id: st.session_state.get("demo_started_at_utc")
            for room_id in room_ids
        },
        current_wall_time_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        demo_current_chunk=current_chunk,
        demo_total_chunks=total_chunks,
    )
    result = run_detection(observed_data, params)
    st.session_state["demo_detection_result"] = result
    if st.sidebar.button("Save Results", key="demo_save_sidebar", width="stretch"):
        saved_files, session_path = save_result_and_session(
            result, f"Demo Mode {current_chunk + 1}/{total_chunks}"
        )
        st.sidebar.success(f"Saved {len(saved_files)} files to {session_path.name}.")

    progress_position = chunk_ids.index(current_chunk) + 1
    global_status = demo_global_status(result, current_chunk, warmup_chunks)
    with monitor_tab:
        st.subheader("Overall Summary")
        summary_one = st.columns(6)
        summary_one[0].metric("Total rooms", len(room_ids))
        summary_one[1].metric(
            "Running rooms", len(room_ids) if st.session_state["demo_running"] else 0
        )
        summary_one[2].metric("Total messages", int(observed_data["comment_count"].sum()))
        summary_one[3].metric("Highlights", len(result["highlights"]))
        summary_one[4].metric(
            "Monitor Time", format_elapsed_time(current_chunk * chunk_duration_seconds)
        )
        summary_one[5].metric("Global status", global_status)
        st.caption(f"Progress: {progress_position} / {total_chunks}")
        st.progress(progress_position / total_chunks)
        render_demo_room_cards(result, observed_data, st.session_state["demo_running"])
    with charts_tab:
        if len(result["timeline"]) < 2:
            st.info("Not enough chunks observed yet.")
        else:
            if detection_mode == "synchronized_event":
                st.plotly_chart(
                    build_total_chart(result), width="stretch", config={"displaylogo": False}
                )
            st.plotly_chart(
                build_room_chart(result), width="stretch", config={"displaylogo": False}
            )
            st.plotly_chart(
                build_threshold_chart(result), width="stretch", config={"displaylogo": False}
            )
    with highlights_tab:
        st.subheader("Detected highlights")
        render_highlight_list(result)
        if st.button("Save Demo Results", width="stretch"):
            saved_files, session_path = save_result_and_session(
                result, f"Demo Mode {progress_position}/{total_chunks}"
            )
            st.success(
                f"Saved {len(saved_files)} files and history session {session_path.name}."
            )
    with history_tab:
        render_history_section()
    with about_tab:
        render_settings_about()


st.title("Danmaku Highlight Recorder")
st.caption("Multi-room live comment spike detector")
st.markdown(
    """
    <div class="prototype-note">
    Sample CSV works offline. Demo Mode simulates real-time monitoring without an
    API key. YouTube monitoring uses the official YouTube Data API when configured.
    This app does not save MP4 files.
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("Data Source")
data_source = st.sidebar.selectbox("Data Source", DATA_SOURCES, index=0)
uploaded_file = None
connector_config_summary = {}
source_inputs = {}

if data_source == "Sample CSV":
    uploaded_file = st.sidebar.file_uploader("Sample CSV", type=["csv"])
    connector_config_summary = {
        "uploaded_csv_provided": uploaded_file is not None,
        "using_bundled_sample": uploaded_file is None,
    }
elif data_source == "Demo Mode":
    connector_config_summary = {
        "using_bundled_sample": True,
        "simulated_realtime": True,
    }
    st.sidebar.info(
        "Demo Mode replays sample_danmaku.csv one chunk at a time. No API key is needed."
    )
elif data_source == "YouTube Live Chat API":
    st.sidebar.markdown("**在下面粘贴直播网址（每行一个）**")
    source_inputs["rooms_text"] = st.sidebar.text_area(
        "YouTube 直播间输入框",
        key="youtube_live_rooms",
        placeholder=(
            "Room 1,KW2RYCUEnwo\n"
            "Room 2,TO5nhqXgY98\n\n"
            "也可以只输入：\nKW2RYCUEnwo\nTO5nhqXgY98"
        ),
        height=160,
        help=(
            "最简单的方式是一行粘贴一个 YouTube 直播网址。也支持使用 "
            "room_A,网址 的格式为直播间命名。"
        ),
    )
    st.sidebar.caption(
        "每行一个直播间。可以填写 名称,video_id，也可以只粘贴网址或 video_id。"
    )
    st.sidebar.button(
        "应用直播间列表",
        key="apply_youtube_rooms",
        type="primary",
        width="stretch",
    )
    source_inputs["api_key"] = st.sidebar.text_input(
        "YouTube Data API key",
        type="password",
        key="youtube_api_key",
        value=os.environ.get("YOUTUBE_API_KEY", ""),
    )
    st.sidebar.caption(
        "The key remains in the current local session and is never written to results."
    )
    try:
        configured_youtube_rooms = parse_youtube_rooms_input(
            source_inputs["rooms_text"]
        )
        if configured_youtube_rooms:
            st.sidebar.markdown("**Parsed rooms:**")
            for config in configured_youtube_rooms.values():
                st.sidebar.caption(
                    f"- {config['display_name']}: {config['video_id']}"
                )
    except ValueError as error:
        configured_youtube_rooms = {}
        st.sidebar.warning(str(error))
    connector_config_summary = {
        "youtube_room_count": len(configured_youtube_rooms),
        "youtube_room_ids": list(configured_youtube_rooms),
        "room_display_names": {
            room_id: config["display_name"]
            for room_id, config in configured_youtube_rooms.items()
        },
        "room_video_ids": {
            room_id: config["video_id"]
            for room_id, config in configured_youtube_rooms.items()
        },
        "video_ids_provided": bool(configured_youtube_rooms),
        "api_key_provided": bool(source_inputs["api_key"]),
    }
elif data_source == "Twitch Chat / IRC":
    source_inputs["channel_name"] = st.sidebar.text_input("Twitch channel name")
    source_inputs["oauth_token"] = st.sidebar.text_input(
        "Twitch OAuth token", type="password"
    )
    connector_config_summary = {
        "channel_name_provided": bool(source_inputs["channel_name"]),
        "token_provided": bool(source_inputs["oauth_token"]),
    }
elif data_source == "Bilibili Live Open Platform":
    source_inputs["room_id"] = st.sidebar.text_input("Bilibili room_id")
    source_inputs["access_key"] = st.sidebar.text_input(
        "Bilibili access key", type="password"
    )
    connector_config_summary = {
        "room_id_provided": bool(source_inputs["room_id"]),
        "access_key_provided": bool(source_inputs["access_key"]),
    }
else:
    source_inputs["path"] = st.sidebar.text_input(
        "Screenshot directory or video path"
    )
    st.sidebar.caption(
        "Prototype only. OCR accuracy is affected by moving, overlapping and "
        "transparent comments."
    )
    connector_config_summary = {
        "path_provided": bool(source_inputs["path"]),
    }

st.sidebar.header("Detection Parameters")
detection_mode_label = st.sidebar.selectbox(
    "Detection Mode",
    options=list(MODE_LABELS),
    help=(
        "Use synchronized mode when rooms watch the same event. Use independent "
        "mode when each room streams different content."
    ),
)
detection_mode = MODE_LABELS[detection_mode_label]
chunk_duration_seconds = st.sidebar.number_input(
    "Chunk duration (seconds)", min_value=1, max_value=300, value=10, step=1
)
warmup_chunks = st.sidebar.number_input(
    "Warm-up chunks", min_value=0, max_value=120, value=6, step=1
)
threshold_calculation_label = st.sidebar.selectbox(
    "Threshold calculation mode", ["Rolling threshold", "Global threshold"]
)
threshold_calculation_mode = (
    "rolling" if threshold_calculation_label == "Rolling threshold" else "global"
)
rolling_window_minutes = st.sidebar.number_input(
    "Rolling window (minutes)",
    min_value=0.5,
    max_value=120.0,
    value=5.0,
    step=0.5,
    disabled=threshold_calculation_mode != "rolling",
)
st.sidebar.caption(
    f"Warm-up period: first {int(warmup_chunks)} chunks learn the baseline only."
)

if data_source == "Demo Mode":
    demo_pre_seconds = st.sidebar.number_input(
        "Pre-highlight buffer (seconds)", min_value=0, max_value=600, value=20, step=10
    )
    demo_post_seconds = st.sidebar.number_input(
        "Post-highlight cooldown (seconds)", min_value=0, max_value=600, value=20, step=10
    )
    demo_std_multiplier = st.sidebar.number_input(
        "Standard deviation multiplier",
        min_value=0.1, max_value=10.0, value=2.0, step=0.1,
    )
    demo_rooms = sorted(load_from_csv(SAMPLE_FILE)["room_id"].unique().tolist())
    if detection_mode == "synchronized_event":
        demo_min_active_rooms = st.sidebar.number_input(
            "Minimum active rooms",
            min_value=1,
            max_value=len(demo_rooms),
            value=min(2, len(demo_rooms)),
            step=1,
        )
    else:
        demo_min_active_rooms = 1
    render_demo_mode(
        load_from_csv(SAMPLE_FILE),
        detection_mode,
        int(chunk_duration_seconds),
        int(warmup_chunks),
        threshold_calculation_mode,
        float(rolling_window_minutes),
        int(demo_pre_seconds),
        int(demo_post_seconds),
        float(demo_std_multiplier),
        int(demo_min_active_rooms),
    )
    st.stop()

if data_source == "YouTube Live Chat API":
    youtube_pre_seconds = st.sidebar.number_input(
        "Pre-highlight buffer (seconds)", min_value=0, max_value=600, value=20, step=10
    )
    youtube_post_seconds = st.sidebar.number_input(
        "Post-highlight cooldown (seconds)", min_value=0, max_value=600, value=20, step=10
    )
    youtube_std_multiplier = st.sidebar.number_input(
        "Standard deviation multiplier",
        min_value=0.1,
        max_value=10.0,
        value=2.0,
        step=0.1,
    )
    if detection_mode == "synchronized_event":
        configured_room_count = max(1, len(configured_youtube_rooms))
        youtube_min_active_rooms = st.sidebar.number_input(
            "Minimum active rooms",
            min_value=1,
            max_value=configured_room_count,
            value=min(2, configured_room_count),
            step=1,
        )
    else:
        youtube_min_active_rooms = 1
    render_youtube_monitor(
        configured_youtube_rooms,
        source_inputs["api_key"],
        detection_mode,
        int(chunk_duration_seconds),
        int(warmup_chunks),
        threshold_calculation_mode,
        float(rolling_window_minutes),
        int(youtube_pre_seconds),
        int(youtube_post_seconds),
        float(youtube_std_multiplier),
        int(youtube_min_active_rooms),
    )
    st.stop()

try:
    if data_source == "Sample CSV":
        source_data = load_ui_data(uploaded_file)
    elif data_source == "Twitch Chat / IRC":
        source_data = fetch_twitch_chat(
            source_inputs["channel_name"],
            source_inputs["oauth_token"],
            int(chunk_duration_seconds),
        )
    elif data_source == "Bilibili Live Open Platform":
        source_data = fetch_bilibili_live_comments(
            source_inputs["room_id"],
            source_inputs["access_key"],
            int(chunk_duration_seconds),
        )
    else:
        source_data = estimate_comment_count_from_screen(
            source_inputs["path"], int(chunk_duration_seconds)
        )
except (ValueError, FileNotFoundError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.stop()

if source_data.empty:
    connector_message = source_data.attrs.get(
        "connector_message",
        "This connector is a future extension. Current prototype uses sample CSV by default.",
    )
    st.warning(connector_message)
    st.info(
        "This connector is a future extension. Select Sample CSV to run the "
        "current prototype. No external request was made."
    )
    st.stop()

available_rooms = sorted(source_data["room_id"].unique().tolist())

pre_highlight_seconds = st.sidebar.number_input(
    "Pre-highlight buffer (seconds)", min_value=0, max_value=600, value=20, step=10
)
post_highlight_seconds = st.sidebar.number_input(
    "Post-highlight cooldown (seconds)", min_value=0, max_value=600, value=20, step=10
)
if detection_mode == "synchronized_event" and threshold_calculation_mode == "global":
    threshold_mode = st.sidebar.radio(
        "Threshold mode", ["auto_mean_std", "manual_total_count"]
    )
else:
    threshold_mode = "auto_mean_std"
    if detection_mode == "independent_room":
        st.sidebar.info(
            "Independent mode calculates a separate threshold for every selected room."
        )
std_multiplier = st.sidebar.number_input(
    "Standard deviation multiplier",
    min_value=0.1,
    max_value=10.0,
    value=2.0,
    step=0.1,
    disabled=False,
)
if detection_mode == "synchronized_event" and threshold_calculation_mode == "global":
    manual_threshold = st.sidebar.number_input(
        "Manual total-count threshold",
        min_value=0.0,
        value=100.0,
        step=5.0,
        disabled=threshold_mode != "manual_total_count",
    )
else:
    manual_threshold = 100.0
selected_rooms = st.sidebar.multiselect(
    "Rooms participating in detection",
    options=available_rooms,
    default=available_rooms,
)
if detection_mode == "synchronized_event":
    min_active_rooms = st.sidebar.number_input(
        "Minimum simultaneously active rooms",
        min_value=1,
        max_value=max(1, len(selected_rooms)),
        value=min(2, max(1, len(selected_rooms))),
        step=1,
    )
else:
    min_active_rooms = 1

run_clicked = st.sidebar.button(
    "Run Detection", type="primary", width="stretch"
)

if run_clicked:
    if not selected_rooms:
        st.error("Select at least one room before running detection.")
    else:
        params = DetectionParams(
            detection_mode=detection_mode,
            data_source=data_source,
            connector_config_summary=connector_config_summary,
            chunk_duration_seconds=int(chunk_duration_seconds),
            warmup_chunks=int(warmup_chunks),
            threshold_calculation_mode=threshold_calculation_mode,
            rolling_window_minutes=float(rolling_window_minutes),
            pre_highlight_seconds=int(pre_highlight_seconds),
            post_highlight_seconds=int(post_highlight_seconds),
            threshold_mode=threshold_mode,
            std_multiplier=float(std_multiplier),
            manual_threshold=float(manual_threshold),
            min_active_rooms=int(min_active_rooms),
            selected_rooms=selected_rooms,
            current_wall_time_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        )
        try:
            st.session_state["detection_result"] = run_detection(source_data, params)
        except ValueError as error:
            st.error(str(error))

result = st.session_state.get("detection_result")
if result is not None and (
    "detection_mode" not in result.get("params", {})
    or "data_source" not in result.get("params", {})
    or "warmup_chunks" not in result.get("params", {})
):
    st.session_state.pop("detection_result", None)
    result = None
save_clicked = st.sidebar.button(
    "Save Results",
    width="stretch",
    disabled=result is None,
)
clear_clicked = st.sidebar.button("Clear Session", width="stretch")

if clear_clicked:
    st.session_state.pop("detection_result", None)
    result = None

if save_clicked and result is not None:
    saved_files, session_path = save_result_and_session(
        result, "Sample CSV Detection"
    )
    st.sidebar.success(
        f"Saved {len(saved_files)} files and history {session_path.name}."
    )

sample_status = "🟢 Ready" if result is None else (
    "🔴 Active" if result["highlights"] else "🟢 Normal"
)
render_dashboard_header(data_source, detection_mode, sample_status)
monitor_tab, charts_tab, highlights_tab, history_tab, about_tab = st.tabs(
    ["Monitor", "Charts", "Highlights", "History", "Settings / About"]
)

if result is None:
    with monitor_tab:
        left, right = st.columns([1.4, 1])
        with left:
            st.subheader("Loaded sample data")
            st.dataframe(source_data.head(18), width="stretch", hide_index=True)
        with right:
            st.subheader("Dataset summary")
            st.metric("Rows", len(source_data))
            st.metric("Rooms", source_data["room_id"].nunique())
            st.metric("Chunks", source_data["chunk_id"].nunique())
        st.info("Set parameters in the sidebar and click Run Detection.")
    with charts_tab:
        st.info("Run detection to display interactive charts.")
    with highlights_tab:
        st.info("Run detection to inspect and export highlights.")
    with history_tab:
        render_history_section()
    with about_tab:
        render_settings_about()
    st.stop()

result_mode = result["params"]["detection_mode"]
mode_name = MODE_DISPLAY[result_mode]
threshold_label = "Global threshold" if result_mode == "synchronized_event" else "Room thresholds"
threshold_value = (
    f"{result['global_threshold']:.2f}"
    if result["global_threshold"] is not None
    else f"{len(result['room_thresholds'])} calculated"
)

with monitor_tab:
    st.caption(
        f"{mode_name} · Warm-up: first {result['params']['warmup_chunks']} chunks"
    )
    metrics = st.columns(4)
    metrics[0].metric(threshold_label, threshold_value)
    metrics[1].metric("Highlights", len(result["highlights"]))
    metrics[2].metric("Selected rooms", len(result["params"]["selected_rooms"]))
    metrics[3].metric("Timeline chunks", len(result["timeline"]))
    render_room_status_cards(result)

with charts_tab:
    if result_mode == "synchronized_event":
        st.plotly_chart(
            build_total_chart(result), width="stretch", config={"displaylogo": False}
        )
    st.plotly_chart(
        build_room_chart(result), width="stretch", config={"displaylogo": False}
    )
    st.plotly_chart(
        build_threshold_chart(result), width="stretch", config={"displaylogo": False}
    )
    with st.expander("Threshold details"):
        st.dataframe(result["room_stats"], width="stretch", hide_index=True)

with highlights_tab:
    st.subheader("Detected highlights")
    render_highlight_list(result)
    if result["highlights"]:
        st.caption("Use Save Results in the sidebar to export the current analysis.")

with history_tab:
    render_history_section()
with about_tab:
    render_settings_about()
