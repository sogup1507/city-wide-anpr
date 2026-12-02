"""Analytics, cross-camera plate matching, and trajectory tracking for ANPR events."""

from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
import math
import re

import pandas as pd

import database

INDIAN_PLATE_PATTERN = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]?[A-Z]{1,3}\d{4}$")
EARTH_RADIUS_KM = 6371.0
DEFAULT_COOLDOWN_SEC = 15.0
DEFAULT_MAX_SPEED_KMH = 140.0


def normalize_plate(plate_text):
    """Normalize plate text by stripping non-alphanumeric chars and uppercasing."""
    if plate_text is None:
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(plate_text).upper())


def is_valid_indian_plate(plate_text):
    """Return True if the normalized plate matches the standard Indian plate pattern."""
    norm = normalize_plate(plate_text)
    return bool(INDIAN_PLATE_PATTERN.match(norm))


def _to_float(value):
    """Safely convert Decimal/int/float/str to finite float, or None if missing/invalid."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        try:
            num = float(value)
        except (TypeError, ValueError, OverflowError, InvalidOperation):
            return None
        return num if math.isfinite(num) else None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError, InvalidOperation):
        return None
    return num if math.isfinite(num) else None


def _parse_timestamp(value):
    """Parse datetime/Timestamp/ISO string into a naive datetime, or return None."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        dt = value.to_pydatetime()
        return dt.replace(tzinfo=None) if dt.tzinfo else dt
    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo else value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return dt.replace(tzinfo=None) if dt.tzinfo else dt
        except ValueError:
            parsed = pd.to_datetime(text, errors="coerce")
            if pd.isna(parsed):
                return None
            dt = parsed.to_pydatetime()
            return dt.replace(tzinfo=None) if dt.tzinfo else dt
    return None


def _is_valid_lat_lon(lat, lon):
    """Return True when lat is in [-90, 90] and lon is in [-180, 180]."""
    return (
        lat is not None
        and lon is not None
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def haversine_km(lat1, lon1, lat2, lon2):
    """Compute straight-line great-circle distance in km, or None if coords are missing/out of range."""
    f_lat1 = _to_float(lat1)
    f_lon1 = _to_float(lon1)
    f_lat2 = _to_float(lat2)
    f_lon2 = _to_float(lon2)
    if not (_is_valid_lat_lon(f_lat1, f_lon1) and _is_valid_lat_lon(f_lat2, f_lon2)):
        return None
    phi1, lam1, phi2, lam2 = (math.radians(c) for c in (f_lat1, f_lon1, f_lat2, f_lon2))
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(dlam / 2.0) ** 2)
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return round(EARTH_RADIUS_KM * c, 3)


def build_camera_lookup(cameras):
    """Build a camera_id -> metadata dict with float coordinates from camera rows."""
    lookup = {}
    for cam in cameras or []:
        cid = cam.get("camera_id")
        if cid is None:
            continue
        lat = _to_float(cam.get("latitude") if "latitude" in cam else cam.get("lat"))
        lon = _to_float(
            cam.get("longitude")
            if "longitude" in cam
            else cam.get("lon", cam.get("lng"))
        )
        lookup[cid] = {
            "camera_id": cid,
            "camera_name": cam.get("camera_name") or f"Camera {cid}",
            "location": cam.get("location") or "",
            "latitude": lat,
            "longitude": lon,
        }
    return lookup


def _hamming_distance(a, b):
    """Return Hamming distance for equal-length strings, or None if lengths differ."""
    if len(a) != len(b):
        return None
    return sum(ch1 != ch2 for ch1, ch2 in zip(a, b))


def is_one_char_fuzzy_match(plate_a, plate_b):
    """Return True if two normalized plates have length >= 6, same state prefix, and differ by 1 char."""
    a = normalize_plate(plate_a)
    b = normalize_plate(plate_b)
    if not a or not b or a == b or len(a) < 6 or len(a) != len(b):
        return False
    if a[:2] != b[:2]:
        return False
    return _hamming_distance(a, b) == 1


def _prepare_events(detections, camera_lookup):
    """Normalize detection rows and enrich them with parsed timestamps and camera info."""
    prepared = []
    for row in detections or []:
        norm_plate = normalize_plate(row.get("plate_number") or row.get("plate_text"))
        if not norm_plate:
            continue
        cid = row.get("camera_id")
        cam_info = camera_lookup.get(cid, {})
        ts = _parse_timestamp(row.get("timestamp"))
        conf = _to_float(row.get("confidence"))
        lat = _to_float(row.get("latitude")) if row.get("latitude") is not None else cam_info.get("latitude")
        lon = _to_float(row.get("longitude")) if row.get("longitude") is not None else cam_info.get("longitude")

        prepared.append(
            {
                "vehicle_id": row.get("vehicle_id"),
                "plate_number": norm_plate,
                "raw_plate": row.get("plate_number") or row.get("plate_text") or norm_plate,
                "valid_indian_format": is_valid_indian_plate(norm_plate),
                "camera_id": cid,
                "camera_name": row.get("camera_name") or cam_info.get("camera_name") or f"Camera {cid}",
                "location": row.get("location") or cam_info.get("location") or "",
                "latitude": lat,
                "longitude": lon,
                "timestamp": ts,
                "confidence": conf,
                "track_id": row.get("track_id"),
            }
        )
    return prepared


def _sort_events_chronologically(events):
    """Sort events by timestamp ascending, placing rows with missing timestamps last."""
    return sorted(
        events,
        key=lambda e: (
            e["timestamp"] is None,
            e["timestamp"] or datetime.max,
            str(e.get("camera_id") or ""),
            e.get("track_id") if e.get("track_id") is not None else -1,
        ),
    )


def collapse_same_camera_duplicates(events, cooldown_sec=DEFAULT_COOLDOWN_SEC):
    """Collapse repeated detections at the same camera anchored to the first event in each cluster."""
    if not events:
        return []

    by_cam_plate = defaultdict(list)
    for ev in events:
        by_cam_plate[(ev.get("camera_id"), ev["plate_number"])].append(ev)

    collapsed = []
    for _, group in by_cam_plate.items():
        ordered = _sort_events_chronologically(group)
        clusters = []
        for ev in ordered:
            if not clusters:
                clusters.append([ev])
                continue
            anchor_ts = clusters[-1][0]["timestamp"]
            curr_ts = ev["timestamp"]
            if (
                anchor_ts is not None
                and curr_ts is not None
                and 0.0 <= (curr_ts - anchor_ts).total_seconds() <= cooldown_sec
            ):
                clusters[-1].append(ev)
            else:
                clusters.append([ev])

        for cluster in clusters:
            best = max(
                cluster,
                key=lambda item: (
                    item["confidence"] is not None,
                    item["confidence"] if item["confidence"] is not None else -1.0,
                    item["timestamp"] is not None,
                ),
            ).copy()
            best["collapsed_sightings"] = len(cluster)
            collapsed.append(best)

    return _sort_events_chronologically(collapsed)


def match_vehicle_groups(events, fuzzy_match=False):
    """Group collapsed events by exact plate, optionally linking 1-char fuzzy matches."""
    if not events:
        return []

    exact_groups = defaultdict(list)
    for ev in events:
        exact_groups[ev["plate_number"]].append(ev)

    if not fuzzy_match:
        groups = []
        for plate, items in exact_groups.items():
            ordered = _sort_events_chronologically(items)
            for item in ordered:
                item["match_type"] = "exact"
                item["is_uncertain"] = False
            groups.append(
                {
                    "canonical_plate": plate,
                    "matched_plates": [plate],
                    "match_type": "exact",
                    "is_uncertain": False,
                    "events": ordered,
                }
            )
        return sorted(groups, key=lambda g: g["canonical_plate"])

    # Anchor fuzzy clustering on strongest exact groups to avoid transitive 2-char drift.
    def _group_strength(item_pair):
        plate, items = item_pair
        confs = [i["confidence"] for i in items if i["confidence"] is not None]
        avg_conf = sum(confs) / len(confs) if confs else -1.0
        return (len(items), int(is_valid_indian_plate(plate)), avg_conf, plate)

    ordered_plates = sorted(exact_groups.items(), key=_group_strength, reverse=True)
    clusters = []
    for plate, items in ordered_plates:
        target = None
        for cluster in clusters:
            if is_one_char_fuzzy_match(plate, cluster["canonical_plate"]):
                target = cluster
                break
        if target is None:
            clusters.append(
                {
                    "canonical_plate": plate,
                    "matched_plates": [plate],
                    "exact_items": list(items),
                    "fuzzy_items": [],
                }
            )
        else:
            target["matched_plates"].append(plate)
            target["fuzzy_items"].extend(items)

    groups = []
    for cluster in clusters:
        is_fuzzy = len(cluster["fuzzy_items"]) > 0
        combined = []
        for item in cluster["exact_items"]:
            copy_item = item.copy()
            copy_item["match_type"] = "exact"
            copy_item["is_uncertain"] = False
            combined.append(copy_item)
        for item in cluster["fuzzy_items"]:
            copy_item = item.copy()
            copy_item["match_type"] = "fuzzy_1char"
            copy_item["is_uncertain"] = True
            combined.append(copy_item)

        ordered = _sort_events_chronologically(combined)
        groups.append(
            {
                "canonical_plate": cluster["canonical_plate"],
                "matched_plates": sorted(cluster["matched_plates"]),
                "match_type": "fuzzy_1char" if is_fuzzy else "exact",
                "is_uncertain": is_fuzzy,
                "events": ordered,
            }
        )

    return sorted(groups, key=lambda g: g["canonical_plate"])


def evaluate_transition(prev_event, curr_event, max_plausible_speed_kmh=DEFAULT_MAX_SPEED_KMH):
    """Evaluate time delta, Haversine distance, and transition plausibility between two hops.

    implied_min_speed_kmh is strictly a straight-line lower-bound estimate derived from
    great-circle distance and requires trustworthy, synchronized capture timestamps.
    """
    prev_ts = prev_event.get("timestamp")
    curr_ts = curr_event.get("timestamp")
    same_camera = prev_event.get("camera_id") == curr_event.get("camera_id")

    time_diff_sec = None
    if prev_ts is not None and curr_ts is not None:
        time_diff_sec = round((curr_ts - prev_ts).total_seconds(), 2)

    distance_km = haversine_km(
        prev_event.get("latitude"),
        prev_event.get("longitude"),
        curr_event.get("latitude"),
        curr_event.get("longitude"),
    )

    if same_camera:
        return {
            "time_diff_sec": time_diff_sec,
            "distance_km": 0.0 if distance_km is not None else None,
            "implied_min_speed_kmh": None,
            "is_impossible_transition": bool(time_diff_sec is not None and time_diff_sec < 0),
            "transition_status": "negative_time_delta" if (time_diff_sec is not None and time_diff_sec < 0) else "same_camera",
            "transition_note": "Repeated sighting at same camera",
        }

    if time_diff_sec is None:
        return {
            "time_diff_sec": None,
            "distance_km": distance_km,
            "implied_min_speed_kmh": None,
            "is_impossible_transition": False,
            "transition_status": "insufficient_timestamp",
            "transition_note": "Missing timestamp; implied lower-bound speed and transition plausibility unavailable",
        }

    if time_diff_sec < 0:
        return {
            "time_diff_sec": time_diff_sec,
            "distance_km": distance_km,
            "implied_min_speed_kmh": None,
            "is_impossible_transition": True,
            "transition_status": "negative_time_delta",
            "transition_note": "Negative time difference between consecutive detections",
        }

    if distance_km is None:
        return {
            "time_diff_sec": time_diff_sec,
            "distance_km": None,
            "implied_min_speed_kmh": None,
            "is_impossible_transition": False,
            "transition_status": "insufficient_coordinates",
            "transition_note": "Missing or invalid camera coordinates; distance and implied lower-bound speed unavailable",
        }

    if time_diff_sec == 0:
        impossible = distance_km > 0.05
        return {
            "time_diff_sec": 0.0,
            "distance_km": distance_km,
            "implied_min_speed_kmh": None,
            "is_impossible_transition": impossible,
            "transition_status": "simultaneous_different_cameras" if impossible else "co_located_zero_delta",
            "transition_note": (
                "Simultaneous detections at distinct cameras"
                if impossible
                else "Zero time difference at co-located cameras"
            ),
        }

    implied_min_speed_kmh = round(distance_km / (time_diff_sec / 3600.0), 2)
    if implied_min_speed_kmh > max_plausible_speed_kmh:
        return {
            "time_diff_sec": time_diff_sec,
            "distance_km": distance_km,
            "implied_min_speed_kmh": implied_min_speed_kmh,
            "is_impossible_transition": True,
            "transition_status": "implausible_speed",
            "transition_note": (
                f"Straight-line lower-bound speed {implied_min_speed_kmh} km/h exceeds "
                f"{max_plausible_speed_kmh} km/h (assumes synchronized capture timestamps)"
            ),
        }

    return {
        "time_diff_sec": time_diff_sec,
        "distance_km": distance_km,
        "implied_min_speed_kmh": implied_min_speed_kmh,
        "is_impossible_transition": False,
        "transition_status": "plausible",
        "transition_note": "Plausible cross-camera transition (straight-line lower-bound check; assumes synchronized timestamps)",
    }


def build_vehicle_trajectory(
    events,
    fuzzy_match=False,
    same_camera_cooldown_sec=DEFAULT_COOLDOWN_SEC,
    max_plausible_speed_kmh=DEFAULT_MAX_SPEED_KMH,
):
    """Build chronological movement hops and transition flags from prepared events."""
    ordered = _sort_events_chronologically(events)
    if not ordered:
        return []

    hops = []
    for idx, ev in enumerate(ordered):
        if idx == 0:
            transition = {
                "time_diff_sec": None,
                "distance_km": None,
                "implied_min_speed_kmh": None,
                "is_impossible_transition": False,
                "transition_status": "origin",
                "transition_note": "Initial sighting",
            }
        else:
            transition = evaluate_transition(
                ordered[idx - 1],
                ev,
                max_plausible_speed_kmh=max_plausible_speed_kmh,
            )

        hops.append(
            {
                "hop_index": idx + 1,
                "plate_number": ev["plate_number"],
                "camera_id": ev["camera_id"],
                "camera_name": ev["camera_name"],
                "location": ev["location"],
                "latitude": ev["latitude"],
                "longitude": ev["longitude"],
                "timestamp": ev["timestamp"],
                "confidence": ev["confidence"],
                "track_id": ev["track_id"],
                "collapsed_sightings": ev.get("collapsed_sightings", 1),
                "match_type": ev.get("match_type", "fuzzy_1char" if fuzzy_match else "exact"),
                "is_uncertain": bool(ev.get("is_uncertain", False)),
                **transition,
            }
        )
    return hops


def build_cross_camera_trajectories(
    detections,
    cameras=None,
    fuzzy_match=False,
    same_camera_cooldown_sec=DEFAULT_COOLDOWN_SEC,
    max_plausible_speed_kmh=DEFAULT_MAX_SPEED_KMH,
    min_distinct_cameras=2,
):
    """Match detections across cameras and reconstruct chronological vehicle trajectories."""
    camera_lookup = build_camera_lookup(cameras)
    prepared = _prepare_events(detections, camera_lookup)
    if not prepared:
        return []

    collapsed = collapse_same_camera_duplicates(prepared, cooldown_sec=same_camera_cooldown_sec)
    groups = match_vehicle_groups(collapsed, fuzzy_match=fuzzy_match)

    trajectories = []
    for group in groups:
        distinct_cams = {ev["camera_id"] for ev in group["events"] if ev.get("camera_id") is not None}
        if len(distinct_cams) < min_distinct_cameras:
            continue

        hops = build_vehicle_trajectory(
            group["events"],
            fuzzy_match=group["is_uncertain"],
            same_camera_cooldown_sec=same_camera_cooldown_sec,
            max_plausible_speed_kmh=max_plausible_speed_kmh,
        )
        if group["is_uncertain"]:
            for hop in hops:
                hop["is_uncertain"] = True
        valid_distances = [h["distance_km"] for h in hops if h["distance_km"] is not None]
        valid_times = [h["timestamp"] for h in hops if h["timestamp"] is not None]
        total_duration_sec = (
            round((valid_times[-1] - valid_times[0]).total_seconds(), 2)
            if len(valid_times) >= 2
            else None
        )

        trajectories.append(
            {
                "canonical_plate": group["canonical_plate"],
                "matched_plates": group["matched_plates"],
                "match_type": group["match_type"],
                "is_uncertain": group["is_uncertain"],
                "distinct_cameras": len(distinct_cams),
                "total_hops": len(hops),
                "first_seen": valid_times[0] if valid_times else None,
                "last_seen": valid_times[-1] if valid_times else None,
                "total_duration_sec": total_duration_sec,
                "total_distance_km": round(sum(valid_distances), 3) if valid_distances else None,
                "has_impossible_transition": any(h["is_impossible_transition"] for h in hops),
                "route_summary": " -> ".join(h["camera_name"] for h in hops),
                "hops": hops,
            }
        )

    return sorted(trajectories, key=lambda t: (-t["distinct_cameras"], -t["total_hops"], t["canonical_plate"]))


def get_vehicle_movement_history(
    plate_query,
    fuzzy_match=False,
    same_camera_cooldown_sec=DEFAULT_COOLDOWN_SEC,
    max_plausible_speed_kmh=DEFAULT_MAX_SPEED_KMH,
):
    """Query MySQL via database.py and return chronological movement history for matching plate(s)."""
    norm_query = normalize_plate(plate_query)
    if not norm_query:
        return []

    cameras = database.get_cameras()
    if fuzzy_match and len(norm_query) >= 6:
        raw_events = database.get_detection_events(limit=5000)
        filtered = [
            ev
            for ev in raw_events
            if norm_query in normalize_plate(ev.get("plate_number"))
            or is_one_char_fuzzy_match(norm_query, ev.get("plate_number"))
        ]
    else:
        filtered = database.search_vehicle_detections(norm_query)

    return build_cross_camera_trajectories(
        filtered,
        cameras=cameras,
        fuzzy_match=fuzzy_match,
        same_camera_cooldown_sec=same_camera_cooldown_sec,
        max_plausible_speed_kmh=max_plausible_speed_kmh,
        min_distinct_cameras=1,
    )


def load_cross_camera_trajectories(
    fuzzy_match=False,
    same_camera_cooldown_sec=DEFAULT_COOLDOWN_SEC,
    max_plausible_speed_kmh=DEFAULT_MAX_SPEED_KMH,
    limit=5000,
    min_distinct_cameras=2,
):
    """Fetch detection events and cameras from MySQL and compute cross-camera trajectories."""
    cameras = database.get_cameras()
    detections = database.get_detection_events(limit=limit)
    return build_cross_camera_trajectories(
        detections,
        cameras=cameras,
        fuzzy_match=fuzzy_match,
        same_camera_cooldown_sec=same_camera_cooldown_sec,
        max_plausible_speed_kmh=max_plausible_speed_kmh,
        min_distinct_cameras=min_distinct_cameras,
    )


def fetch_camera_traffic_summary(start_dt=None, end_dt=None, counts=None, cameras=None):
    """Return camera-wise traffic counts enriched with float coordinates as a DataFrame."""
    columns = [
        "camera_id",
        "camera_name",
        "location",
        "latitude",
        "longitude",
        "total_detections",
        "unique_vehicles",
    ]
    raw_counts = database.get_camera_traffic_counts(start_dt=start_dt, end_dt=end_dt) if counts is None else counts
    if not raw_counts:
        return pd.DataFrame(columns=columns)

    cam_rows = database.get_cameras() if cameras is None else cameras
    cam_lookup = build_camera_lookup(cam_rows)

    enriched = []
    for row in raw_counts:
        cid = row.get("camera_id")
        cam_meta = cam_lookup.get(cid, {})
        enriched.append(
            {
                "camera_id": cid,
                "camera_name": row.get("camera_name") or cam_meta.get("camera_name") or f"Camera {cid}",
                "location": row.get("location") or cam_meta.get("location") or "",
                "latitude": cam_meta.get("latitude"),
                "longitude": cam_meta.get("longitude"),
                "total_detections": int(row.get("total_detections") or 0),
                "unique_vehicles": int(row.get("unique_vehicles") or 0),
            }
        )
    return pd.DataFrame(enriched, columns=columns)


def fetch_time_based_traffic(freq="hour", camera_id=None, start_dt=None, end_dt=None, rows=None):
    """Return time-bucketed traffic volume per camera as a sorted DataFrame."""
    columns = [
        "time_bucket",
        "camera_id",
        "camera_name",
        "detection_count",
        "unique_vehicles",
    ]
    raw_rows = (
        database.get_traffic_timeseries(
            freq=freq,
            camera_id=camera_id,
            start_dt=start_dt,
            end_dt=end_dt,
        )
        if rows is None
        else rows
    )
    if not raw_rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(raw_rows)
    for col in columns:
        if col not in df.columns:
            df[col] = None
    df["detection_count"] = pd.to_numeric(df["detection_count"], errors="coerce").fillna(0).astype(int)
    df["unique_vehicles"] = pd.to_numeric(df["unique_vehicles"], errors="coerce").fillna(0).astype(int)
    return df[columns].sort_values(["time_bucket", "camera_id"]).reset_index(drop=True)


def summarize_traffic_analytics(camera_df, timeseries_df, detections=None):
    """Compute concise summary KPIs from camera counts, timeseries, and optional detections."""
    busiest_camera = None
    if camera_df is not None and not camera_df.empty and camera_df["total_detections"].sum() > 0:
        top_cam = camera_df.sort_values("total_detections", ascending=False).iloc[0]
        busiest_camera = {
            "camera_id": int(top_cam["camera_id"]) if pd.notna(top_cam["camera_id"]) else None,
            "camera_name": top_cam["camera_name"],
            "total_detections": int(top_cam["total_detections"]),
        }

    peak_bucket = None
    if timeseries_df is not None and not timeseries_df.empty:
        grouped = timeseries_df.groupby("time_bucket", as_index=False)["detection_count"].sum()
        if not grouped.empty and grouped["detection_count"].sum() > 0:
            top_bucket = grouped.sort_values("detection_count", ascending=False).iloc[0]
            peak_bucket = {
                "time_bucket": str(top_bucket["time_bucket"]),
                "detection_count": int(top_bucket["detection_count"]),
            }

    state_counts = {}
    valid_format_count = 0
    total_checked = 0
    for row in detections or []:
        norm = normalize_plate(row.get("plate_number") or row.get("plate_text"))
        if not norm:
            continue
        total_checked += 1
        if is_valid_indian_plate(norm):
            valid_format_count += 1
        if len(norm) >= 2 and norm[:2].isalpha():
            state_counts[norm[:2]] = state_counts.get(norm[:2], 0) + 1

    return {
        "busiest_camera": busiest_camera,
        "peak_time_bucket": peak_bucket,
        "state_code_counts": dict(Counter(state_counts).most_common()),
        "valid_format_count": valid_format_count,
        "total_checked_events": total_checked,
    }
