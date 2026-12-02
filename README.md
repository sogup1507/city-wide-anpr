# City-Wide AI Engine for Multi-Camera ANPR Trajectory Tracking and Urban Traffic Analytics

An AI-powered Automatic Number Plate Recognition (ANPR) system designed to detect Indian vehicle number plates, track vehicles, associate sightings across multiple cameras, maintain vehicle movement records, and visualize traffic analytics through an interactive dashboard.

This project extends an existing YOLO-based ANPR pipeline with multi-camera analytics, MySQL integration, vehicle journey history, plate normalization, and a Streamlit dashboard.

## Key Features

- **Automatic Number Plate Recognition:** Detects vehicle number plates using YOLO and extracts text using EasyOCR.
- **Vehicle Tracking:** Uses ByteTrack to maintain vehicle identities across video frames.
- **Indian Number Plate Normalization:** Applies position-aware character normalization to improve the consistency of recognized registration numbers.
- **Cross-Camera Matching:** Associates vehicle sightings across different registered cameras using recognized plate numbers and timestamps.
- **Vehicle Journey History:** Organizes detection events chronologically to demonstrate movement between camera locations.
- **MySQL Integration:** Stores vehicle information, camera details, and individual detection events.
- **Interactive Dashboard:** Provides a Streamlit interface for exploring vehicle records, camera activity, trajectories, and traffic analytics.
- **Road Route Visualization:** Uses OSRM to retrieve estimated driving routes between camera locations.
- **Demo Watchlist:** Includes a demonstration blacklist/watchlist workflow using fictional vehicle records.

## System Architecture

```text
                Input Video
                     |
                     v
              YOLO Detection
                     |
                     v
              ByteTrack Tracking
                     |
                     v
                Plate Crops
                     |
                     v
                 EasyOCR
                     |
                     v
          Plate Normalization
                     |
                     v
             Plate Recognition
                     |
                     v
              MySQL Database
                     |
          +----------+----------+
          |                     |
          v                     v
    Vehicle Records       Detection Events
          |                     |
          +----------+----------+
                     |
                     v
          Cross-Camera Analytics
                     |
                     v
            Trajectory Analysis
                     |
                     v
          Streamlit Dashboard
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Object Detection | YOLO (Ultralytics) |
| Object Tracking | ByteTrack |
| Optical Character Recognition | EasyOCR |
| Image Processing | OpenCV |
| Data Processing | Pandas |
| Database | MySQL |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Road Routing | OSRM |
| Model Hosting | Hugging Face |

## Project Structure

```text
indian-number-plate-recognition/
│
├── .streamlit/
│   └── secrets.toml.example
│
├── anpr.py
├── analytics.py
├── app.py
├── blacklist_demo.py
├── database.py
├── plate_normalizer.py
├── schema.sql
├── bytetrack_custom.yaml
├── requirements.txt
├── LICENSE
├── README.md
│
├── test_multicamera_demo.py
└── test_normalizer.py
```

Generated outputs, local credentials, model weights, test media, and diagnostic scripts are intentionally excluded from version control.

## Getting Started

### 1. Prerequisites

- Python 3.11
- MySQL Server 8.0 or compatible version
- Git
- Internet connection for downloading model weights and retrieving OSRM routes

A compatible PyTorch installation is also required for the YOLO and EasyOCR components. GPU acceleration depends on installing a PyTorch build compatible with the system's CUDA environment.

### 2. Clone the Repository

```bash
git clone https://github.com/sogup1507/city-wide-anpr.git
cd city-wide-anpr
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the appropriate PyTorch build for your system if it is not installed or if GPU support needs to be configured.

### 5. Model Weights

The YOLO detection weights are hosted on Hugging Face:

https://huggingface.co/subash1652007/indian-plate-ocr

The application can download the required `yolo_best.pt` file automatically.

Alternatively, download the weights manually and place them inside a local directory. Supply that directory through `--weights-dir` when running the command-line application.

## Database Setup

The project uses MySQL to maintain camera information, unique vehicle records, and individual detection events.

### 1. Create the Database and Tables

Run the provided SQL script:

```bash
mysql -u root -p < schema.sql
```

The script creates the `sih26127` database and the required tables:

- `cameras` — registered camera information and coordinates.
- `vehicles` — unique vehicle registration numbers.
- `detection_events` — camera-wise vehicle sightings, timestamps, confidence values, and tracking IDs.

### 2. Configure Database Credentials

A sample Streamlit configuration is provided at:

```text
.streamlit/secrets.toml.example
```

Copy it to:

```text
.streamlit/secrets.toml
```

Update the MySQL connection details with your local credentials.

**Important:** Never commit `secrets.toml` or other files containing passwords or credentials.

## Running the ANPR Pipeline

The command-line application processes a video, detects vehicles and number plates, tracks vehicles, and recognizes plate text.

Basic usage:

```bash
python anpr.py --video path/to/input_video.mp4
```

### Command-Line Options

| Argument | Required | Description |
|---|---|---|
| `--video` | Yes | Input video file |
| `--out` | No | Path for the annotated output video |
| `--csv` | No | Save detection results to the specified CSV file |
| `--save-crops` | No | Folder in which to save the best plate crop per vehicle |
| `--ocr-every` | No | Read plates every Nth frame |
| `--min-width` | No | Ignore plates narrower than the specified width in pixels |
| `--det-conf` | No | YOLO detection confidence threshold |
| `--hf-repo` | No | Hugging Face repository containing the model weights |
| `--weights-dir` | No | Local directory containing `yolo_best.pt`; skips model download |
| `--camera-id` | No | Registered camera ID in the MySQL database |
| `--save-db` | No | Save detected vehicle records to MySQL |

Example with database storage:

```bash
python anpr.py --video path/to/input_video.mp4 --camera-id 1 --save-db
```

Use a camera ID that already exists in the database.

## Running the Dashboard

Start the Streamlit dashboard with:

```bash
streamlit run app.py
```

The dashboard provides an interface for exploring:

- Registered cameras and their locations.
- Recognized vehicle records.
- Camera-wise detection events.
- Vehicle journey histories.
- Cross-camera movement analytics.
- Demonstration watchlist information.
- Map-based camera and trajectory visualization.

## Multi-Camera Trajectory Analytics

The analytics module associates vehicle sightings from different cameras using recognized registration numbers and detection timestamps.

The general workflow is:

1. Retrieve vehicle detection events from the database.
2. Group sightings using recognized number plates.
3. Arrange events chronologically.
4. Associate detections across registered cameras.
5. Estimate movement intervals and distances between camera locations.
6. Present the resulting trajectories and analytics in the dashboard.

Track IDs are local to an individual camera or video stream. They are not treated as globally unique vehicle identifiers.

Cross-camera association primarily relies on recognized registration numbers and timestamps. Optional fuzzy matching can help identify uncertain one-character differences, but such matches should not be treated as confirmed identities.

## Demonstration Setup

The project includes a demonstration using camera locations in Jabalpur, Madhya Pradesh:

- Camera 1 — Napier Town
- Camera 2 — Wright Town
- Camera 3 — Civic Centre
- Camera 4 — Gorakhpur

The map coordinates are illustrative and are not surveyed CCTV installation coordinates.

The demonstration combines actual video-processing output with manually seeded sample records to illustrate multi-camera analytics. In particular, some vehicle sightings are simulated database entries rather than detections obtained from real camera footage.

These records are intended to demonstrate the workflow and should not be interpreted as evidence of an operational city-wide surveillance network.

## Road Route Visualization

The dashboard uses the public OSRM routing service:

https://router.project-osrm.org/

It requests estimated driving routes between camera coordinates and visualizes the returned route geometry.

- Route requests use a 10-second timeout.
- Successful route results are cached for one hour.
- If a request fails or no route is returned, the application continues without that route geometry.
- OSRM route durations are estimates and do not represent live traffic conditions.

Because the camera locations are illustrative, the resulting distances and durations are also demonstration estimates.

## Current Limitations

- The project is a prototype and does not integrate with a live city-wide CCTV network.
- Camera locations and coordinates are illustrative.
- Some database records are manually seeded for demonstration purposes.
- Cross-camera matching depends on the quality and consistency of recognized number plates.
- OCR confidence values are raw EasyOCR confidence scores and are not calibrated probabilities.
- A valid Indian registration-number format does not guarantee that the recognized plate is correct.
- Fuzzy matching can introduce incorrect associations and should be treated as uncertain.
- Vehicle movement is inferred from camera locations and timestamps rather than continuous GPS tracking.
- Route distances are estimated between camera locations and do not represent actual vehicle GPS paths.
- The maximum plausible vehicle speed is a configurable heuristic, not a scientifically validated traffic threshold.
- Reliable long-distance number plate recognition has not yet been established.

## Privacy and Responsible Use

Vehicle registration numbers can be used to identify vehicles and may indirectly identify individuals.

Use this project only with video footage and data that you are authorized to process. Follow applicable privacy, data protection, and surveillance regulations.

Demonstration records and fictional watchlist entries must not be interpreted as real-world criminal or suspicious-vehicle information.

## Acknowledgements

This repository builds upon the original work:

**Original repository:**
https://github.com/subash9940/indian-number-plate-recognition

**Original author:** Subash M (`subash9940`)

The original project provided the initial YOLO-based number plate detection and OCR pipeline. This repository retains the original project history and license while extending the implementation with EasyOCR-based recognition, plate normalization, multi-camera analytics, MySQL integration, vehicle journey history, and a Streamlit dashboard.

## Licensing and Model Provenance

### Source Code

This repository retains the GNU Affero General Public License v3.0 (AGPL-3.0). Refer to the `LICENSE` file for the full terms.

### YOLO Detection Weights

The YOLO detection weights are obtained from:

https://huggingface.co/subash1652007/indian-plate-ocr

The model card identifies the YOLO weights as AGPL-3.0 and documents the use of a Roboflow dataset with separate terms.

However, the Hugging Face repository also displays overall `non-commercial-research-only` license metadata. Users should review the repository's current licensing information and the underlying dataset terms before redistributing the weights or using them commercially.

### Historical TrOCR Weights

The original implementation included fine-tuned TrOCR weights based on `microsoft/trocr-small-printed`.

Those historical weights were documented as restricted to non-commercial research and educational use because of the licensing terms of the training dataset.

TrOCR is not part of the current active OCR pipeline, which uses EasyOCR.

### Third-Party Components and Datasets

YOLO, EasyOCR, ByteTrack, OpenCV, Streamlit, and other third-party components remain subject to their respective licenses.

Training datasets, source images, and model weights may carry additional restrictions. Users are responsible for reviewing applicable terms before redistribution or deployment.