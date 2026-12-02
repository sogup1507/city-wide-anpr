-- City-Wide ANPR Project
-- Database schema for MySQL 8.0+

CREATE DATABASE IF NOT EXISTS sih26127;
USE sih26127;

-- Camera information
CREATE TABLE IF NOT EXISTS cameras (
    camera_id INT NOT NULL AUTO_INCREMENT,
    camera_name VARCHAR(100) NOT NULL,
    location VARCHAR(255) NOT NULL,
    latitude DECIMAL(10,7) DEFAULT NULL,
    longitude DECIMAL(10,7) DEFAULT NULL,
    PRIMARY KEY (camera_id)
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci;

-- Unique vehicle records
CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id INT NOT NULL AUTO_INCREMENT,
    plate_number VARCHAR(20) NOT NULL,
    created_at TIMESTAMP NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (vehicle_id),
    UNIQUE KEY plate_number (plate_number)
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci;

-- Individual vehicle detection events
CREATE TABLE IF NOT EXISTS detection_events (
    event_id INT NOT NULL AUTO_INCREMENT,
    vehicle_id INT NOT NULL,
    camera_id INT NOT NULL,
    timestamp DATETIME NOT NULL,
    confidence FLOAT DEFAULT NULL,
    track_id INT DEFAULT NULL,
    PRIMARY KEY (event_id),
    KEY vehicle_id (vehicle_id),
    KEY camera_id (camera_id),
    CONSTRAINT detection_events_ibfk_1
        FOREIGN KEY (vehicle_id)
        REFERENCES vehicles (vehicle_id),
    CONSTRAINT detection_events_ibfk_2
        FOREIGN KEY (camera_id)
        REFERENCES cameras (camera_id)
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci;
