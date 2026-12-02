"""Fictional demonstration watchlist for ANPR dashboard alert previews.

DEMO / FICTIONAL DATA ONLY:
Entries in this module are purely fictional test plates for SIH 26127
demonstration purposes. They do not represent real vehicles or persons,
and nothing in this module is written to MySQL.
"""

import analytics

DEMO_LABEL = "DEMO / FICTIONAL DATA"

DEMO_BLACKLIST = [
    {
        "plate_number": "MP20DEMO11",
        "category": "Stolen Vehicle (Fictional)",
        "severity": "HIGH",
        "reason": "Simulated stolen vehicle alert for command-center demo",
        "is_demo": True,
    },
    {
        "plate_number": "MH01DEMO42",
        "category": "E-Challan Watchlist (Fictional)",
        "severity": "MEDIUM",
        "reason": "Simulated pending toll/traffic violation demo entry",
        "is_demo": True,
    },
    {
        "plate_number": "DL01DEMO99",
        "category": "Security Watchlist (Fictional)",
        "severity": "HIGH",
        "reason": "Simulated restricted-zone entry alert for MVP demo",
        "is_demo": True,
    },
    {
        "plate_number": "KA05DEMO77",
        "category": "Expired Fitness (Fictional)",
        "severity": "LOW",
        "reason": "Simulated compliance check demo entry",
        "is_demo": True,
    },
]


def get_demo_blacklist():
    """Return a copy of the fictional demonstration blacklist with normalized plates."""
    entries = []
    for item in DEMO_BLACKLIST:
        norm = analytics.normalize_plate(item["plate_number"])
        entries.append(
            {
                "plate_number": item["plate_number"],
                "normalized_plate": norm,
                "category": item["category"],
                "severity": item["severity"],
                "reason": item["reason"],
                "demo_label": DEMO_LABEL,
                "is_demo": True,
            }
        )
    return entries


def check_blacklist_matches(detections, blacklist=None):
    """Match detection records against the fictional blacklist using normalized plates."""
    if not detections:
        return []

    entries = blacklist if blacklist is not None else get_demo_blacklist()
    watchlist_by_plate = {
        analytics.normalize_plate(entry.get("plate_number")): entry
        for entry in entries
        if analytics.normalize_plate(entry.get("plate_number"))
    }
    if not watchlist_by_plate:
        return []

    alerts = []
    for row in detections:
        raw_plate = row.get("plate_number") or row.get("plate_text") or ""
        norm_plate = analytics.normalize_plate(raw_plate)
        if not norm_plate or norm_plate not in watchlist_by_plate:
            continue

        entry = watchlist_by_plate[norm_plate]
        alerts.append(
            {
                "plate_number": norm_plate,
                "camera_id": row.get("camera_id"),
                "camera_name": row.get("camera_name") or f"Camera {row.get('camera_id')}",
                "location": row.get("location") or "",
                "timestamp": row.get("timestamp"),
                "confidence": row.get("confidence"),
                "track_id": row.get("track_id"),
                "category": entry.get("category", "Fictional Watchlist"),
                "severity": entry.get("severity", "MEDIUM"),
                "reason": entry.get("reason", ""),
                "demo_label": DEMO_LABEL,
                "is_demo": True,
            }
        )

    return alerts
