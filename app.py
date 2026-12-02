"""SIH 26127 — Multi-Camera ANPR Trajectory Tracking & Urban Traffic Analytics Dashboard."""

import json
import urllib.request
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics
import blacklist_demo
import database

st.set_page_config(
    page_title="SIH 26127 | ANPR Urban Traffic Command Center",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

COMMAND_CENTER_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #10203D 0%, #070D19 55%, #050912 100%);
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #091122;
        border-right: 1px solid #1E3A5F;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #0D182D 0%, #0A1324 100%);
        border: 1px solid #1E3A5F;
        border-left: 4px solid #3B82F6;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
    }
    div[data-testid="stMetric"] label {
        color: #93C5FD !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.03em;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }
    .cc-header {
        background: linear-gradient(90deg, rgba(30, 58, 95, 0.45) 0%, rgba(15, 23, 42, 0.85) 100%);
        border: 1px solid #254B7C;
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 16px;
    }
    .cc-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
    }
    .cc-subtitle {
        font-size: 0.9rem;
        color: #93C5FD;
        margin-top: 4px;
    }
    .badge-normal {
        display: inline-block;
        background: rgba(34, 197, 94, 0.16);
        color: #4ADE80;
        border: 1px solid rgba(34, 197, 94, 0.45);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-alert {
        display: inline-block;
        background: rgba(239, 68, 68, 0.18);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.55);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-demo {
        display: inline-block;
        background: rgba(59, 130, 246, 0.18);
        color: #60A5FA;
        border: 1px solid rgba(59, 130, 246, 0.5);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .alert-card {
        background: linear-gradient(145deg, rgba(127, 29, 29, 0.35), rgba(15, 23, 42, 0.9));
        border: 1px solid #EF4444;
        border-left: 5px solid #EF4444;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .safeguard-box {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid #1E3A5F;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 0.84rem;
        color: #CBD5E1;
        margin-bottom: 12px;
    }
</style>
"""
st.markdown(COMMAND_CENTER_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0C1628",
    font=dict(color="#E2E8F0"),
    margin=dict(l=20, r=20, t=40, b=20),
)


@st.cache_data(ttl=15, show_spinner=False)
def cached_overview_metrics():
    return database.get_overview_metrics()


@st.cache_data(ttl=15, show_spinner=False)
def cached_cameras():
    return database.get_cameras()


@st.cache_data(ttl=15, show_spinner=False)
def cached_detection_events(camera_id=None, min_conf=0.0, limit=500):
    return database.get_detection_events(camera_id=camera_id, min_conf=min_conf, limit=limit)


@st.cache_data(ttl=15, show_spinner=False)
def cached_camera_traffic_summary():
    return analytics.fetch_camera_traffic_summary()


@st.cache_data(ttl=15, show_spinner=False)
def cached_time_based_traffic(freq="hour", camera_id=None):
    return analytics.fetch_time_based_traffic(freq=freq, camera_id=camera_id)


@st.cache_data(ttl=15, show_spinner=False)
def cached_cross_camera_trajectories(fuzzy_match=False, limit=5000):
    return analytics.load_cross_camera_trajectories(
        fuzzy_match=fuzzy_match,
        limit=limit,
        min_distinct_cameras=2,
    )


@st.cache_data(ttl=15, show_spinner=False)
def cached_vehicle_history(plate_query, fuzzy_match=False):
    return analytics.get_vehicle_movement_history(plate_query, fuzzy_match=fuzzy_match)


def format_timestamp(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Unavailable"
    return str(value)


def format_confidence(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.2f}"


def style_plotly(fig):
    fig.update_layout(**PLOTLY_LAYOUT)
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#1E293B")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#1E293B")
    return fig


@st.cache_data(ttl=3600, show_spinner=False)
def get_fastest_road_route(start_lat, start_lon, end_lat, end_lon):
    """Fetch the fastest driving route between two camera locations using OSRM."""

    try:
        url = (
            "https://router.project-osrm.org/route/v1/driving/"
            f"{start_lon},{start_lat};{end_lon},{end_lat}"
            "?overview=full&geometries=geojson"
        )

        request = urllib.request.Request(
            url,
            headers={"User-Agent": "SIH26127-ANPR-Demo/1.0"},
        )

        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))

        if data.get("code") != "Ok" or not data.get("routes"):
            return None

        coordinates = data["routes"][0]["geometry"]["coordinates"]

        return {
            "lat": [point[1] for point in coordinates],
            "lon": [point[0] for point in coordinates],
            "distance_km": data["routes"][0]["distance"] / 1000,
            "duration_min": data["routes"][0]["duration"] / 60,
        }

    except Exception:
        return None


def build_camera_map_figure(camera_df, selected_trajectory=None, use_osm_tiles=True):
    """Build a Plotly map of simulated camera locations and an optional demonstration trajectory."""
    valid_cams = camera_df.dropna(subset=["latitude", "longitude"]).copy()
    if valid_cams.empty:
        return None

    center_lat = float(valid_cams["latitude"].mean())
    center_lon = float(valid_cams["longitude"].mean())

    if use_osm_tiles:
        fig = go.Figure()

        if selected_trajectory and selected_trajectory.get("hops"):
            hop_points = [
                h
                for h in selected_trajectory["hops"]
                if h.get("latitude") is not None and h.get("longitude") is not None
            ]
            if len(hop_points) >= 2:
                for i in range(len(hop_points) - 1):
                    start = hop_points[i]
                    end = hop_points[i + 1]

                    road_route = get_fastest_road_route(
                        float(start["latitude"]),
                        float(start["longitude"]),
                        float(end["latitude"]),
                        float(end["longitude"]),
                    )

                    if road_route:
                        route_lat = road_route["lat"]
                        route_lon = road_route["lon"]
                        route_name = "Fastest Road Route"
                    else:
                        route_lat = [start["latitude"], end["latitude"]]
                        route_lon = [start["longitude"], end["longitude"]]
                        route_name = "Straight-Line Fallback"

                    fig.add_trace(
                        go.Scattermap(
                            lat=route_lat,
                            lon=route_lon,
                            mode="lines",
                            line=dict(width=4, color="#38BDF8"),
                            name=route_name,
                            hoverinfo="name",
                        )
                    )

                fig.add_trace(
                    go.Scattermap(
                        lat=[h["latitude"] for h in hop_points],
                        lon=[h["longitude"] for h in hop_points],
                        mode="markers+text",
                        marker=dict(size=10, color="#38BDF8"),
                        text=[
                            f"Hop #{h['hop_index']}: {h['camera_name']}"
                            for h in hop_points
                        ],
                        hovertext=[
                            f"{h['camera_name']} ({format_timestamp(h['timestamp'])})"
                            for h in hop_points
                        ],
                        hoverinfo="text",
                        name="Camera Detection Points",
                    )
                )

        colors = [
            "#22C55E" if int(cnt) > 0 else "#64748B"
            for cnt in valid_cams["total_detections"]
        ]
        fig.add_trace(
            go.Scattermap(
                lat=valid_cams["latitude"].tolist(),
                lon=valid_cams["longitude"].tolist(),
                mode="markers+text",
                marker=dict(size=15, color=colors),
                text=valid_cams["camera_name"].tolist(),
                textposition="top center",
                name="Simulated Cameras",
                hovertext=[
                    (
                        f"<b>{row['camera_name']}</b> (Simulated Node)<br>"
                        f"Location: {row['location']}<br>"
                        f"Detections: {int(row['total_detections'])} | Unique: {int(row['unique_vehicles'])}"
                    )
                    for _, row in valid_cams.iterrows()
                ],
                hoverinfo="text",
            )
        )
        fig.update_layout(
            map=dict(
                style="carto-darkmatter",
                center=dict(lat=center_lat, lon=center_lon),
                zoom=12.4,
            ),
            height=430,
            legend=dict(orientation="h", y=1.02, x=0),
            **PLOTLY_LAYOUT,
        )
        return fig

    # Offline-safe coordinate scatter fallback
    fig = go.Figure()
    if selected_trajectory and selected_trajectory.get("hops"):
        hop_points = [
            h
            for h in selected_trajectory["hops"]
            if h.get("latitude") is not None and h.get("longitude") is not None
        ]
        if len(hop_points) >= 2:
            fig.add_trace(
                go.Scatter(
                    x=[h["longitude"] for h in hop_points],
                    y=[h["latitude"] for h in hop_points],
                    mode="lines+markers",
                    line=dict(width=3, color="#38BDF8"),
                    marker=dict(size=10, color="#38BDF8"),
                    name="Demo Route Sequence",
                )
            )
    fig.add_trace(
        go.Scatter(
            x=valid_cams["longitude"],
            y=valid_cams["latitude"],
            mode="markers+text",
            marker=dict(
                size=14,
                color=[
                    "#22C55E" if int(cnt) > 0 else "#64748B"
                    for cnt in valid_cams["total_detections"]
                ],
            ),
            text=valid_cams["camera_name"],
            textposition="top center",
            name="Simulated Cameras",
        )
    )
    fig.update_layout(
        xaxis_title="Longitude (Simulated)",
        yaxis_title="Latitude (Simulated)",
        height=430,
        **PLOTLY_LAYOUT,
    )
    fig.update_xaxes(gridcolor="#1E293B")
    fig.update_yaxes(gridcolor="#1E293B")
    return fig


def main():
    st.markdown(
        """
        <div class="cc-header">
            <p class="cc-title">🚦 City-Wide AI ANPR Traffic Command Center</p>
            <div class="cc-subtitle">
                SIH 26127 MVP &nbsp;|&nbsp; YOLO + ByteTrack + EasyOCR + MySQL &nbsp;|&nbsp;
                <span class="badge-demo">SIMULATED MULTI-CAMERA DEMO</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Command Controls")
        if st.button("Refresh Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        event_limit = st.slider("Max recent records to fetch", min_value=50, max_value=2000, value=500, step=50)

        st.markdown("---")
        st.subheader("System Safeguards")
        st.markdown(
            """
            <div class="safeguard-box">
            <b>Demo & Accuracy Notice:</b><br>
            • Camera coordinates are illustrative simulated locations.<br>
            • Current video timestamps reflect processing time, not synchronized capture clocks.<br>
            • Cross-camera routes are demonstration trajectories only; real speeds are not claimed.<br>
            • OCR confidence is an uncalibrated Easy OCR confidence; valid Indian plate format does not prove OCR accuracy.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Initial read-only data load with graceful DB error handling
    try:
        overview = cached_overview_metrics()
        cameras = cached_cameras()
        all_events = cached_detection_events(limit=event_limit)
        camera_df = cached_camera_traffic_summary()
    except Exception as exc:
        st.error(
            "Unable to load data from MySQL database `sih26127`. "
            "Verify that MySQL is running and `.streamlit/secrets.toml` is configured."
        )
        st.caption(f"Database status detail: {type(exc).__name__}")
        return

    live_blacklist_alerts = blacklist_demo.check_blacklist_matches(all_events)
    alert_plates_set = {a["plate_number"] for a in live_blacklist_alerts}

    with st.sidebar:
        st.markdown(
            '<span class="badge-normal">● MySQL Read-Only Connected</span>',
            unsafe_allow_html=True,
        )
        if live_blacklist_alerts:
            st.markdown(
                f'<br><span class="badge-alert">● {len(live_blacklist_alerts)} Fictional Blacklist Hit(s)</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<br><span class="badge-normal">● 0 Fictional Blacklist Hits</span>',
                unsafe_allow_html=True,
            )

    tab_overview, tab_search, tab_analytics, tab_tracking, tab_blacklist = st.tabs(
        [
            "Overview",
            "Vehicle Search",
            "Traffic Analytics",
            "Cross-Camera Tracking",
            "Blacklist Alerts",
        ]
    )

    # ---------------- A. OVERVIEW ----------------
    with tab_overview:
        st.subheader("City-Wide Detection Summary")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Detections", int(overview.get("total_detections") or 0))
        c2.metric("Unique Vehicles", int(overview.get("unique_vehicles") or 0))
        c3.metric("Registered Vehicles", int(overview.get("registered_vehicles") or 0))
        c4.metric("Total Cameras", int(overview.get("total_cameras") or 0))
        c5.metric("Latest Detection", format_timestamp(overview.get("latest_detection")))

        st.markdown("#### Recent Detection Records")
        if not all_events:
            st.info(
                "No detection events found in MySQL yet. Run `anpr.py --camera-id <id> --save-db` "
                "to populate detection records."
            )
        else:
            f_col1, f_col2 = st.columns([2, 2])
            cam_options = {"All Cameras": None}
            for cam in cameras:
                cam_options[f"{cam['camera_name']} — {cam['location']}"] = cam["camera_id"]
            selected_cam_label = f_col1.selectbox("Filter by Camera", list(cam_options.keys()), key="ov_cam")
            min_score = f_col2.slider(
                "Minimum OCR Score (uncalibrated)",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                key="ov_conf",
            )

            filtered_events = cached_detection_events(
                camera_id=cam_options[selected_cam_label],
                min_conf=min_score,
                limit=event_limit,
            )

            if not filtered_events:
                st.warning("No detection records match the current camera / score filter.")
            else:
                df_events = pd.DataFrame(filtered_events)
                df_events["normalized_plate"] = df_events["plate_number"].apply(analytics.normalize_plate)
                df_events["indian_format_valid"] = df_events["normalized_plate"].apply(
                    analytics.is_valid_indian_plate
                )
                df_events["status"] = df_events["normalized_plate"].apply(
                    lambda p: "FICTIONAL BLACKLIST (DEMO)" if p in alert_plates_set else "NORMAL"
                )
                df_events["confidence_score"] = df_events["confidence"].apply(format_confidence)

                display_cols = [
                    "plate_number",
                    "camera_name",
                    "location",
                    "timestamp",
                    "confidence_score",
                    "track_id",
                    "indian_format_valid",
                    "status",
                ]
                st.dataframe(
                    df_events[display_cols].rename(
                        columns={
                            "plate_number": "Plate Number",
                            "camera_name": "Camera",
                            "location": "Location (Simulated)",
                            "timestamp": "Timestamp",
                            "confidence_score": "OCR Score (Uncalibrated)",
                            "track_id": "Local Track ID",
                            "indian_format_valid": "Format Valid",
                            "status": "Status",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "Note: Local ByteTrack IDs are per-video only (not global vehicle IDs). "
                    "OCR Score is an uncalibrated EasyOCR confidence; valid format does not confirm OCR accuracy."
                )

    # ---------------- B. VEHICLE SEARCH ----------------
    with tab_search:
        st.subheader("Vehicle Registration Search & History")
        s_col1, s_col2 = st.columns([3, 1])
        plate_query = s_col1.text_input(
            "Enter full or partial registration number",
            placeholder="e.g. MH02EU0208 or MH02",
        )
        search_fuzzy = s_col2.checkbox(
            "Enable uncertain 1-char fuzzy match",
            value=False,
            help="Disabled by default. Matches same-length plates sharing the state prefix with 1 differing character.",
            key="search_fuzzy_toggle",
        )
        if search_fuzzy:
            st.warning(
                "Uncertain 1-character fuzzy matching is enabled. Fuzzy hits represent possible OCR character slips "
                "and are NOT verified vehicle identity matches."
            )

        cleaned_query = analytics.normalize_plate(plate_query)
        if not cleaned_query:
            st.info("Enter a full or partial registration number above to inspect detections and movement history.")
        else:
            try:
                exact_rows = database.search_vehicle_detections(cleaned_query)
                history_groups = cached_vehicle_history(cleaned_query, fuzzy_match=search_fuzzy)
            except Exception as exc:
                st.error(f"Vehicle search failed ({type(exc).__name__}).")
                exact_rows, history_groups = [], []

            if not exact_rows and not history_groups:
                st.warning(f"No matching detection records found for `{cleaned_query}`.")
            else:
                if exact_rows:
                    st.markdown("#### Exact / Partial SQL Matching Records")
                    df_match = pd.DataFrame(exact_rows)
                    df_match["match_confidence_type"] = "EXACT / SUBSTRING"
                    df_match["ocr_score"] = df_match["confidence"].apply(format_confidence)
                    st.dataframe(
                        df_match[
                            [
                                "plate_number",
                                "camera_name",
                                "location",
                                "timestamp",
                                "ocr_score",
                                "track_id",
                                "match_confidence_type",
                            ]
                        ].rename(
                            columns={
                                "plate_number": "Plate Number",
                                "camera_name": "Camera",
                                "location": "Location (Simulated)",
                                "timestamp": "Timestamp",
                                "ocr_score": "OCR Score (Uncalibrated)",
                                "track_id": "Local Track ID",
                                "match_confidence_type": "Match Type",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                st.markdown("#### Chronological Movement History")
                if not history_groups:
                    st.info("No movement history entries could be assembled.")
                else:
                    for group in history_groups:
                        uncertain = group.get("is_uncertain", False)
                        badge_html = (
                            '<span class="badge-demo">UNCERTAIN 1-CHAR FUZZY GROUP</span>'
                            if uncertain
                            else '<span class="badge-normal">EXACT NORMALIZED MATCH</span>'
                        )
                        st.markdown(
                            f"**Plate Group:** `{group['canonical_plate']}` &nbsp; {badge_html} &nbsp;|&nbsp; "
                            f"**Cameras Seen:** {group['distinct_cameras']} &nbsp;|&nbsp; "
                            f"**Sightings:** {group['total_hops']}",
                            unsafe_allow_html=True,
                        )
                        if uncertain:
                            st.caption(
                                f"Matched variants in uncertain group: {', '.join(group.get('matched_plates', []))}"
                            )
                        hop_rows = []
                        for hop in group.get("hops", []):
                            hop_rows.append(
                                {
                                    "Hop": hop["hop_index"],
                                    "Plate": hop["plate_number"],
                                    "Camera": hop["camera_name"],
                                    "Location (Simulated)": hop["location"],
                                    "Timestamp": format_timestamp(hop["timestamp"]),
                                    "OCR Score": format_confidence(hop["confidence"]),
                                    "Match Type": "UNCERTAIN FUZZY (1-char)" if hop.get("is_uncertain") else "EXACT",
                                    "Delta Time (s)": hop["time_diff_sec"] if hop["time_diff_sec"] is not None else "—",
                                    "Straight-Line Dist (km)": hop["distance_km"] if hop["distance_km"] is not None else "—",
                                    "Transition Note": hop["transition_note"],
                                }
                            )
                        st.dataframe(pd.DataFrame(hop_rows), use_container_width=True, hide_index=True)

    # ---------------- C. TRAFFIC ANALYTICS ----------------
    with tab_analytics:
        st.subheader("Urban Traffic Analytics")
        t_col1, t_col2 = st.columns([1, 2])
        freq_choice = t_col1.selectbox(
            "Time Aggregation",
            options=["hour", "minute", "day"],
            format_func=lambda x: {"hour": "Hourly", "minute": "Per Minute", "day": "Daily"}[x],
        )
        ts_cam_options = {"All Cameras": None}
        for cam in cameras:
            ts_cam_options[cam["camera_name"]] = cam["camera_id"]
        ts_cam_label = t_col2.selectbox("Time-Series Camera Scope", list(ts_cam_options.keys()))

        try:
            ts_df = cached_time_based_traffic(
                freq=freq_choice,
                camera_id=ts_cam_options[ts_cam_label],
            )
        except Exception as exc:
            st.error(f"Failed to load time-series analytics ({type(exc).__name__}).")
            ts_df = pd.DataFrame()

        summary = analytics.summarize_traffic_analytics(camera_df, ts_df, detections=all_events)

        k1, k2, k3 = st.columns(3)
        busiest = summary.get("busiest_camera")
        peak = summary.get("peak_time_bucket")
        k1.metric(
            "Busiest Camera",
            busiest["camera_name"] if busiest else "No detections",
            f"{busiest['total_detections']} detections" if busiest else None,
        )
        k2.metric(
            "Peak Time Bucket",
            peak["time_bucket"] if peak else "No detections",
            f"{peak['detection_count']} detections" if peak else None,
        )
        k3.metric(
            "Valid Plate Format Rate",
            (
                f"{summary['valid_format_count']}/{summary['total_checked_events']}"
                if summary["total_checked_events"] > 0
                else "0/0"
            ),
            "Format check only (not OCR accuracy)",
        )

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("#### Camera-Wise Detections & Unique Vehicles")
            if camera_df.empty:
                st.info("No cameras registered in the database.")
            else:
                melted = camera_df.melt(
                    id_vars=["camera_name", "location"],
                    value_vars=["total_detections", "unique_vehicles"],
                    var_name="Metric",
                    value_name="Count",
                )
                melted["Metric"] = melted["Metric"].replace(
                    {"total_detections": "Total Detections", "unique_vehicles": "Unique Vehicles"}
                )
                fig_cam = px.bar(
                    melted,
                    x="camera_name",
                    y="Count",
                    color="Metric",
                    barmode="group",
                    color_discrete_map={
                        "Total Detections": "#3B82F6",
                        "Unique Vehicles": "#22C55E",
                    },
                    hover_data=["location"],
                    labels={"camera_name": "Camera"},
                )
                st.plotly_chart(style_plotly(fig_cam), use_container_width=True)

        with chart_col2:
            st.markdown("#### Time-Based Traffic Volume")
            if ts_df.empty:
                st.info("No time-series detection data available for the selected scope.")
            else:
                fig_ts = px.line(
                    ts_df,
                    x="time_bucket",
                    y="detection_count",
                    color="camera_name",
                    markers=True,
                    labels={
                        "time_bucket": f"Time Bucket ({freq_choice})",
                        "detection_count": "Detections",
                        "camera_name": "Camera",
                    },
                )
                st.plotly_chart(style_plotly(fig_ts), use_container_width=True)

        if summary.get("state_code_counts"):
            st.markdown("#### Observed RTO State Prefix Distribution")
            state_df = pd.DataFrame(
                [
                    {"State Code": k, "Detections": v}
                    for k, v in summary["state_code_counts"].items()
                ]
            )
            fig_state = px.bar(
                state_df,
                x="State Code",
                y="Detections",
                color_discrete_sequence=["#38BDF8"],
            )
            st.plotly_chart(style_plotly(fig_state), use_container_width=True)

    # ---------------- D. CROSS-CAMERA TRACKING ----------------
    with tab_tracking:
        st.subheader("Cross-Camera Trajectory Tracking (Simulated Demo)")
        st.markdown(
            """
            <div class="safeguard-box">
            <b>Simulation Safeguards:</b> Camera coordinates are illustrative demonstration nodes in Jabalpur,
            and video timestamps reflect processing time rather than synchronized road clocks. Cross-camera links
            represent demonstration trajectories only — real-world travel times, vehicle identities, and speeds are not claimed.
            </div>
            """,
            unsafe_allow_html=True,
        )

        tr_col1, tr_col2 = st.columns([2, 1])
        track_fuzzy = tr_col1.checkbox(
            "Enable uncertain 1-char fuzzy cross-camera matching",
            value=False,
            help="Disabled by default (exact normalized plate matching only).",
            key="track_fuzzy_toggle",
        )
        use_map_tiles = tr_col2.checkbox(
            "Use online dark map tiles",
            value=True,
            help="Uncheck for offline coordinate-grid mode if internet tiles are unavailable.",
            key="use_map_tiles",
        )

        if track_fuzzy:
            st.warning(
                "Uncertain 1-character fuzzy matching is active. Any fuzzy-linked trajectory is marked UNCERTAIN."
            )

        try:
            trajectories = cached_cross_camera_trajectories(fuzzy_match=track_fuzzy, limit=5000)
        except Exception as exc:
            st.error(f"Could not compute cross-camera trajectories ({type(exc).__name__}).")
            trajectories = []

        selected_traj = None
        if not trajectories:
            cameras_with_hits = int((camera_df["total_detections"] > 0).sum()) if not camera_df.empty else 0
            st.info(
                f"No cross-camera vehicle trajectories available yet "
                f"({cameras_with_hits} of {len(camera_df)} simulated cameras currently have detections). "
                "Trajectories appear automatically once the same normalized plate is detected across 2 or more cameras."
            )
        else:
            traj_labels = [
                (
                    f"{t['canonical_plate']} — {t['route_summary']} "
                    f"({'UNCERTAIN FUZZY' if t['is_uncertain'] else 'EXACT'})"
                )
                for t in trajectories
            ]
            chosen_idx = st.selectbox(
                "Select Cross-Camera Trajectory",
                options=list(range(len(trajectories))),
                format_func=lambda idx: traj_labels[idx],
            )
            selected_traj = trajectories[chosen_idx]

            st.markdown("#### Selected Demonstration Route")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Canonical Plate", selected_traj["canonical_plate"])
            m2.metric("Distinct Cameras", selected_traj["distinct_cameras"])
            m3.metric(
                "Demo Delta (sec)",
                selected_traj["total_duration_sec"] if selected_traj["total_duration_sec"] is not None else "N/A",
            )
            m4.metric(
                "Straight-Line Dist (km)",
                selected_traj["total_distance_km"] if selected_traj["total_distance_km"] is not None else "N/A",
            )

            if selected_traj["is_uncertain"]:
                st.warning(
                    f"Uncertain 1-char fuzzy match across plate variants: {', '.join(selected_traj['matched_plates'])}"
                )
            if selected_traj["has_impossible_transition"]:
                st.warning(
                    "One or more hops are flagged as non-physical/implausible timing "
                    "(expected when demo clips use unsynchronized processing timestamps)."
                )

            hop_table = [
                {
                    "Hop #": h["hop_index"],
                    "Camera": h["camera_name"],
                    "Location (Simulated)": h["location"],
                    "Timestamp": format_timestamp(h["timestamp"]),
                    "Plate Read": h["plate_number"],
                    "Match Type": "UNCERTAIN FUZZY" if h.get("is_uncertain") else "EXACT",
                    "Delta Time (s)": h["time_diff_sec"] if h["time_diff_sec"] is not None else "—",
                    "Straight-Line Dist (km)": h["distance_km"] if h["distance_km"] is not None else "—",
                    "Transition Check": h["transition_note"],
                }
                for h in selected_traj["hops"]
            ]
            st.dataframe(pd.DataFrame(hop_table), use_container_width=True, hide_index=True)

        st.markdown("#### Simulated Camera Network Map")
        map_fig = build_camera_map_figure(
            camera_df,
            selected_trajectory=selected_traj,
            use_osm_tiles=use_map_tiles,
        )
        if map_fig is None:
            st.warning("Camera coordinates are missing or invalid; map cannot be rendered.")
        else:
            st.plotly_chart(map_fig, use_container_width=True)
            st.caption(
                "Green markers: simulated cameras with detections | Gray markers: simulated cameras with 0 detections. "
                "Coordinates are illustrative demo data."
            )

    # ---------------- E. BLACKLIST ALERTS ----------------
    with tab_blacklist:
        st.subheader("Watchlist & Blacklist Alerts")
        st.markdown(
            """
            <div class="alert-card">
                <span class="badge-alert">DEMO / FICTIONAL DATA</span>
                <strong style="color:#FCA5A5;"> Fictional Demonstration Watchlist Only</strong><br>
                <span style="color:#E2E8F0;font-size:0.88rem;">
                    All plates below are fictional entries stored locally in memory for MVP demonstration.
                    No real person or vehicle is implied to be blacklisted, and no blacklist data is written to MySQL.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Live MySQL Detections Checked Against Fictional Watchlist")
        if not all_events:
            st.info("No live detection events in MySQL to check against the fictional watchlist.")
        elif not live_blacklist_alerts:
            st.success("0 live MySQL detections matched the fictional demonstration watchlist.")
        else:
            for alert in live_blacklist_alerts:
                st.markdown(
                    f"""
                    <div class="alert-card">
                        <span class="badge-alert">{alert['demo_label']} — {alert['severity']}</span>
                        <strong style="color:#FEE2E2;margin-left:8px;">Plate: {alert['plate_number']}</strong><br>
                        <span style="color:#E2E8F0;font-size:0.88rem;">
                            Camera: {alert['camera_name']} ({alert['location']}) &nbsp;|&nbsp;
                            Time: {format_timestamp(alert['timestamp'])} &nbsp;|&nbsp;
                            Category: {alert['category']} — {alert['reason']}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with st.expander("View Fictional Demonstration Watchlist Entries", expanded=True):
            demo_entries = blacklist_demo.get_demo_blacklist()
            st.dataframe(
                pd.DataFrame(demo_entries)[
                    ["plate_number", "category", "severity", "reason", "demo_label"]
                ].rename(
                    columns={
                        "plate_number": "Fictional Plate",
                        "category": "Category",
                        "severity": "Severity",
                        "reason": "Demo Note",
                        "demo_label": "Classification",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("#### In-Memory Fictional Alert Preview (No DB Write)")
        preview_plate = st.selectbox(
            "Simulate an incoming detection using a fictional watchlist plate",
            options=[item["plate_number"] for item in blacklist_demo.get_demo_blacklist()],
        )
        if st.button("Preview Fictional Alert"):
            simulated_detection = [
                {
                    "plate_number": preview_plate,
                    "camera_id": cameras[0]["camera_id"] if cameras else 1,
                    "camera_name": cameras[0]["camera_name"] if cameras else "Camera 1",
                    "location": cameras[0]["location"] if cameras else "Simulated Junction",
                    "timestamp": "DEMO-PREVIEW-TIMESTAMP",
                    "confidence": None,
                    "track_id": None,
                }
            ]
            preview_hits = blacklist_demo.check_blacklist_matches(simulated_detection)
            for hit in preview_hits:
                st.markdown(
                    f"""
                    <div class="alert-card">
                        <span class="badge-alert">{hit['demo_label']} — IN-MEMORY PREVIEW ({hit['severity']})</span>
                        <strong style="color:#FEE2E2;margin-left:8px;">Simulated Match: {hit['plate_number']}</strong><br>
                        <span style="color:#E2E8F0;font-size:0.88rem;">
                            Simulated Node: {hit['camera_name']} ({hit['location']}) &nbsp;|&nbsp;
                            Category: {hit['category']} — {hit['reason']}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
