
import os
import sys
from getpass import getpass

import mysql.connector

_TIME_BUCKET_FORMATS = {
    "minute": "%Y-%m-%d %H:%i:00",
    "hour": "%Y-%m-%d %H:00:00",
    "day": "%Y-%m-%d 00:00:00",
}


def _is_streamlit_runtime():
    """Return True when executing inside an active Streamlit runtime."""
    if "streamlit" not in sys.modules:
        return False
    import streamlit as st

    runtime = getattr(st, "runtime", None)
    exists_fn = getattr(runtime, "exists", None)
    if callable(exists_fn):
        return bool(exists_fn())
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except (ImportError, AttributeError):
        return False


def _get_streamlit_mysql_config():
    """Return [mysql] dict from st.secrets if present; allow missing secrets file but surface parse errors."""
    import streamlit as st

    try:
        if "mysql" in st.secrets:
            return dict(st.secrets["mysql"])
        return None
    except (FileNotFoundError, KeyError):
        return None
    except Exception as exc:
        if type(exc).__name__ == "StreamlitSecretNotFoundError":
            return None
        raise


def _resolve_db_config():
    """Resolve MySQL connection parameters for Streamlit or CLI execution."""
    if _is_streamlit_runtime():
        st_cfg = _get_streamlit_mysql_config() or {}
        password = st_cfg.get("password") or os.environ.get("MYSQL_PASSWORD")
        if not password:
            raise RuntimeError(
                "MySQL password not found in .streamlit/secrets.toml [mysql] "
                "or MYSQL_PASSWORD environment variable."
            )
        return {
            "host": st_cfg.get("host") or os.environ.get("MYSQL_HOST") or "127.0.0.1",
            "port": int(st_cfg.get("port") or os.environ.get("MYSQL_PORT") or 3306),
            "user": st_cfg.get("user") or os.environ.get("MYSQL_USER") or "root",
            "password": password,
            "database": st_cfg.get("database") or os.environ.get("MYSQL_DATABASE") or "sih26127",
        }

    env_password = os.environ.get("MYSQL_PASSWORD")
    if env_password is not None:
        return {
            "host": os.environ.get("MYSQL_HOST") or "127.0.0.1",
            "port": int(os.environ.get("MYSQL_PORT") or 3306),
            "user": os.environ.get("MYSQL_USER") or "root",
            "password": env_password,
            "database": os.environ.get("MYSQL_DATABASE") or "sih26127",
        }

    if not sys.stdin or not sys.stdin.isatty():
        raise RuntimeError(
            "MySQL credentials unavailable in non-interactive mode. "
            "Configure .streamlit/secrets.toml or MYSQL_PASSWORD."
        )

    password = getpass("Enter MySQL root password: ")
    return {
        "host": "127.0.0.1",
        "port": 3306,
        "user": "root",
        "password": password,
        "database": os.environ.get("MYSQL_DATABASE") or "sih26127",
    }


def get_connection():
    """Create and return a MySQL database connection."""
    config = _resolve_db_config()
    return mysql.connector.connect(**config)


def get_cameras():
    """Retrieve all registered cameras."""

    connection = get_connection()
    cursor = None

    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute("SELECT * FROM cameras ORDER BY camera_id")
        return cursor.fetchall()

    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


def get_or_create_vehicle(cursor, plate_number):
    """Find an existing vehicle or create a new one."""

    cursor.execute(
        """
        INSERT INTO vehicles (plate_number)
        VALUES (%s)
        ON DUPLICATE KEY UPDATE
            vehicle_id = LAST_INSERT_ID(vehicle_id)
        """,
        (plate_number,)
    )

    return cursor.lastrowid


def save_detections_batch(camera_id, detections):
    """
    Save multiple vehicle detections using one connection.

    detections: list of dictionaries containing:
        plate_number, timestamp, confidence, track_id
    """

    if not detections:
        print("No detections to save.")
        return

    connection = get_connection()
    cursor = None

    saved_count = 0

    try:
        cursor = connection.cursor()
        for detection in detections:

            vehicle_id = get_or_create_vehicle(
                cursor,
                detection["plate_number"]
            )

            cursor.execute(
                """
                INSERT INTO detection_events
                (vehicle_id, camera_id, timestamp, confidence, track_id)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    vehicle_id,
                    camera_id,
                    detection["timestamp"],
                    detection["confidence"],
                    detection["track_id"]
                )
            )

            saved_count += 1

        connection.commit()

        print(
            f"\nSuccessfully saved {saved_count} "
            f"detection events to MySQL."
        )

    except mysql.connector.Error:
        connection.rollback()
        raise

    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


def _run_select(query, params=None, fetchone=False):
    """Execute a read-only SELECT query and return dict row(s)."""
    connection = get_connection()
    cursor = None

    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute(query, params or ())
        return cursor.fetchone() if fetchone else cursor.fetchall()
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


def get_overview_metrics():
    """Retrieve high-level detection, vehicle, and camera counts."""
    query = """
        SELECT
            (SELECT COUNT(*) FROM detection_events) AS total_detections,
            (SELECT COUNT(DISTINCT vehicle_id) FROM detection_events) AS unique_vehicles,
            (SELECT COUNT(*) FROM vehicles) AS registered_vehicles,
            (SELECT COUNT(*) FROM cameras) AS total_cameras,
            (SELECT MAX(timestamp) FROM detection_events) AS latest_detection
    """
    return _run_select(query, fetchone=True) or {
        "total_detections": 0,
        "unique_vehicles": 0,
        "registered_vehicles": 0,
        "total_cameras": 0,
        "latest_detection": None,
    }


def get_detection_events(camera_id=None, start_dt=None, end_dt=None, min_conf=0.0, limit=500):
    """Retrieve joined detection events filtered by camera, time range, and confidence."""
    clauses = []
    params = []

    if min_conf is not None and float(min_conf) > 0.0:
        clauses.append("d.confidence >= %s")
        params.append(float(min_conf))
    if camera_id is not None:
        clauses.append("d.camera_id = %s")
        params.append(int(camera_id))
    if start_dt is not None:
        clauses.append("d.timestamp >= %s")
        params.append(start_dt)
    if end_dt is not None:
        clauses.append("d.timestamp <= %s")
        params.append(end_dt)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, int(limit)))

    query = f"""
        SELECT
            d.vehicle_id,
            v.plate_number,
            d.camera_id,
            c.camera_name,
            c.location,
            d.timestamp,
            d.confidence,
            d.track_id
        FROM detection_events d
        INNER JOIN vehicles v ON d.vehicle_id = v.vehicle_id
        INNER JOIN cameras c ON d.camera_id = c.camera_id
        {where_sql}
        ORDER BY d.timestamp DESC
        LIMIT %s
    """
    return _run_select(query, tuple(params))


def search_vehicle_detections(plate_query):
    """Search detection history for vehicles matching a partial or full plate number."""
    cleaned = (plate_query or "").strip().upper()
    if not cleaned:
        return []

    escaped = cleaned.replace("!", "!!").replace("%", "!%").replace("_", "!_")
    query = """
        SELECT
            d.vehicle_id,
            v.plate_number,
            d.camera_id,
            c.camera_name,
            c.location,
            d.timestamp,
            d.confidence,
            d.track_id
        FROM detection_events d
        INNER JOIN vehicles v ON d.vehicle_id = v.vehicle_id
        INNER JOIN cameras c ON d.camera_id = c.camera_id
        WHERE UPPER(v.plate_number) LIKE %s ESCAPE '!'
        ORDER BY d.timestamp ASC
    """
    return _run_select(query, (f"%{escaped}%",))


def get_camera_traffic_counts(start_dt=None, end_dt=None):
    """Retrieve total and unique vehicle counts per registered camera."""
    join_clauses = ["c.camera_id = d.camera_id"]
    params = []

    if start_dt is not None:
        join_clauses.append("d.timestamp >= %s")
        params.append(start_dt)
    if end_dt is not None:
        join_clauses.append("d.timestamp <= %s")
        params.append(end_dt)

    join_sql = " AND ".join(join_clauses)
    query = f"""
        SELECT
            c.camera_id,
            c.camera_name,
            c.location,
            COUNT(d.vehicle_id) AS total_detections,
            COUNT(DISTINCT d.vehicle_id) AS unique_vehicles
        FROM cameras c
        LEFT JOIN detection_events d ON {join_sql}
        GROUP BY c.camera_id, c.camera_name, c.location
        ORDER BY c.camera_id ASC
    """
    return _run_select(query, tuple(params))


def get_traffic_timeseries(freq="hour", camera_id=None, start_dt=None, end_dt=None):
    """Retrieve time-bucketed detection counts grouped by camera."""
    if freq not in _TIME_BUCKET_FORMATS:
        raise ValueError(f"Unsupported freq '{freq}'. Choose from {list(_TIME_BUCKET_FORMATS)}.")

    fmt = _TIME_BUCKET_FORMATS[freq]
    clauses = []
    params = []

    if camera_id is not None:
        clauses.append("d.camera_id = %s")
        params.append(int(camera_id))
    if start_dt is not None:
        clauses.append("d.timestamp >= %s")
        params.append(start_dt)
    if end_dt is not None:
        clauses.append("d.timestamp <= %s")
        params.append(end_dt)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT
            DATE_FORMAT(d.timestamp, '{fmt}') AS time_bucket,
            d.camera_id,
            c.camera_name,
            COUNT(*) AS detection_count,
            COUNT(DISTINCT d.vehicle_id) AS unique_vehicles
        FROM detection_events d
        INNER JOIN cameras c ON d.camera_id = c.camera_id
        {where_sql}
        GROUP BY DATE_FORMAT(d.timestamp, '{fmt}'), d.camera_id, c.camera_name
        ORDER BY time_bucket ASC, d.camera_id ASC
    """
    return _run_select(query, tuple(params))


if __name__ == "__main__":

    cameras = get_cameras()

    print("\nRegistered Cameras:")

    for camera in cameras:
        print(
            camera["camera_id"],
            camera["camera_name"],
            camera["location"]
        )
