
"""Independent tests for the SIH 26127 multi-camera tracking engine."""

from datetime import datetime, timedelta

import analytics


# --------------------------------------------------
# 1. SIMULATED CAMERA NETWORK
# --------------------------------------------------

cameras = [
    {
        "camera_id": 1,
        "camera_name": "Camera 1",
        "location": "Napier Town",
        "latitude": 23.1675,
        "longitude": 79.9330,
    },
    {
        "camera_id": 2,
        "camera_name": "Camera 2",
        "location": "Wright Town",
        "latitude": 23.1650,
        "longitude": 79.9410,
    },
    {
        "camera_id": 3,
        "camera_name": "Camera 3",
        "location": "Civic Centre",
        "latitude": 23.1690,
        "longitude": 79.9450,
    },
    {
        "camera_id": 4,
        "camera_name": "Camera 4",
        "location": "Gorakhpur",
        "latitude": 23.1510,
        "longitude": 79.9250,
    },
]

BASE_TIME = datetime(2026, 11, 29, 10, 0, 0)


def detection(plate, camera_id, minutes, confidence=0.90, seconds=0):
    """Create one simulated detection event."""

    return {
        "plate_number": plate,
        "camera_id": camera_id,
        "timestamp": BASE_TIME + timedelta(
            minutes=minutes,
            seconds=seconds,
        ),
        "confidence": confidence,
        "track_id": camera_id * 100,
    }


# --------------------------------------------------
# 2. MAIN EXACT-MATCH DATASET
# --------------------------------------------------

detections = [
    # Vehicle A: Camera 1 -> Camera 2 -> Camera 3
    detection("MH02AB1234", 1, 0, 0.80),
    detection("MH02AB1234", 1, 0, 0.85, seconds=5),
    detection("MH02AB1234", 1, 0, 0.95, seconds=8),
    detection("MH02AB1234", 2, 5, 0.92),
    detection("MH02AB1234", 3, 10, 0.94),

    # Vehicle B: Camera 1 -> Camera 4
    detection("TN09XY4567", 1, 2, 0.91),
    detection("TN09XY4567", 4, 8, 0.93),

    # Vehicle C: Camera 2 -> Camera 3
    detection("MH02CD7890", 2, 3, 0.89),
    detection("MH02CD7890", 3, 9, 0.96),

    # Vehicle D: only one camera; should not form a trajectory
    detection("MP20EF1234", 4, 4, 0.90),
]


# --------------------------------------------------
# 3. TEST EXACT CROSS-CAMERA MATCHING
# --------------------------------------------------

print("\nTEST 1: Exact cross-camera matching")

trajectories = analytics.build_cross_camera_trajectories(
    detections,
    cameras=cameras,
    fuzzy_match=False,
)

assert len(trajectories) == 3, (
    f"Expected 3 trajectories, got {len(trajectories)}"
)

vehicle_a = next(
    t for t in trajectories
    if t["canonical_plate"] == "MH02AB1234"
)

assert vehicle_a["distinct_cameras"] == 3
assert vehicle_a["total_hops"] == 3

route = [hop["camera_id"] for hop in vehicle_a["hops"]]
assert route == [1, 2, 3], f"Unexpected route: {route}"

print("PASS: Vehicle A route is Camera 1 -> 2 -> 3")
print("PASS: Single-camera vehicle was correctly excluded")


# --------------------------------------------------
# 4. TEST SAME-CAMERA DUPLICATE COLLAPSING
# --------------------------------------------------

print("\nTEST 2: Duplicate detection handling")

camera_one_hop = vehicle_a["hops"][0]

assert camera_one_hop["collapsed_sightings"] == 3
assert camera_one_hop["confidence"] == 0.95

print("PASS: Three Camera 1 sightings collapsed into one")
print("PASS: Highest-confidence detection was retained")


# --------------------------------------------------
# 5. TEST CHRONOLOGICAL ORDER
# --------------------------------------------------

print("\nTEST 3: Chronological ordering")

timestamps = [
    hop["timestamp"] for hop in vehicle_a["hops"]
]

assert timestamps == sorted(timestamps)

print("PASS: Vehicle trajectory is chronologically ordered")


# --------------------------------------------------
# 6. TEST FUZZY MATCHING SEPARATELY
# --------------------------------------------------

print("\nTEST 4: One-character fuzzy matching")

fuzzy_detections = [
    detection("MH02AB1234", 1, 0, 0.95),
    detection("MH02AB1235", 2, 5, 0.93),
]

# Exact matching should keep these as separate groups.
exact_result = analytics.build_cross_camera_trajectories(
    fuzzy_detections,
    cameras=cameras,
    fuzzy_match=False,
)

assert len(exact_result) == 0

print("PASS: Exact matching did not combine different plate strings")

# Fuzzy matching should group them, but mark the result uncertain.
fuzzy_result = analytics.build_cross_camera_trajectories(
    fuzzy_detections,
    cameras=cameras,
    fuzzy_match=True,
)

assert len(fuzzy_result) == 1

fuzzy_vehicle = fuzzy_result[0]

assert fuzzy_vehicle["is_uncertain"] is True
assert len(fuzzy_vehicle["matched_plates"]) == 2
print("Vehicle uncertainty:", fuzzy_vehicle["is_uncertain"])
print("Hop uncertainty:", [h["is_uncertain"] for h in fuzzy_vehicle["hops"]])
assert all(h["is_uncertain"] for h in fuzzy_vehicle["hops"])

print("PASS: One-character mismatch was grouped")
print("PASS: Fuzzy trajectory was marked UNCERTAIN")


# --------------------------------------------------
# 7. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 48)
print("ALL MULTI-CAMERA TESTS PASSED")
print("=" * 48)

for trajectory in trajectories:
    print(
        f"{trajectory['canonical_plate']} | "
        f"{trajectory['route_summary']} | "
        f"{trajectory['total_hops']} sightings"
    )

print("\nFuzzy matching: PASSED (uncertain match correctly labelled)")
