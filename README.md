# Face Attendance Check

A production-grade, real-time face attendance system that detects, tracks, and identifies persons crossing designated lines using computer vision and face recognition. Supports dual-camera setups (entry/exit), live WebSocket streaming, and cloud database integration with Supabase.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## Features

- **Real-time Person Detection** - YOLOv8-based detection with GPU acceleration
- **Multi-Object Tracking** - ByteTrack algorithm for persistent ID assignment
- **Dual Camera Support** - Separate entry/exit camera pipelines
- **Line Crossing Detection** - Configurable crossing lines with IN/OUT direction
- **Face Recognition** - InsightFace/ArcFace for identity matching
- **Live Dashboard API** - FastAPI with WebSocket streaming
- **Cloud Database** - Supabase integration with pgvector for face search
- **Offline Support** - Local queue when database unavailable
- **Historical Reports** - Daily/hourly statistics with filtering

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        MonitoringServer                              │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │                     EntranceMonitor                             │ │
│  │   ┌──────────────┐  ┌──────────────┐  ┌─────────────────────┐  │ │
│  │   │ YOLOv8       │  │ InsightFace  │  │ EventLogger         │  │ │
│  │   │ Detector     │  │ Recognizer   │  │ (Supabase+offline)  │  │ │
│  │   └──────┬───────┘  └──────┬───────┘  └──────────┬──────────┘  │ │
│  │          │                 │                     │              │ │
│  │   ┌──────▼─────────────────▼─────────────────────▼───────────┐  │ │
│  │   │              CameraPipeline (entry)                      │  │ │
│  │   │   Frame Acquisition → Tracking → Line Crossing → Log    │  │ │
│  │   └──────────────────────────────────────────────────────────┘  │ │
│  │   ┌──────────────────────────────────────────────────────────┐  │ │
│  │   │              CameraPipeline (exit)                       │  │ │
│  │   └──────────────────────────────────────────────────────────┘  │ │
│  └────────────────────────────────────────────────────────────────┘ │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │                      FastAPI Server                             │ │
│  │   REST: /events /reports /identities                           │ │
│  │   WebSocket: /ws/stream/{camera} /ws/events                    │ │
│  └────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │      Supabase         │
                    │  PostgreSQL + pgvector│
                    └───────────────────────┘
```

## Requirements

### Hardware
| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 4 cores | 8+ cores |
| RAM | 8 GB | 16 GB |
| GPU | - | NVIDIA GTX 1060+ (6GB VRAM) |
| Storage | 10 GB | 50 GB |

### Software
- Python 3.10+
- CUDA 11.8+ (for GPU acceleration)
- Git

## Quick Start

### 1. Clone Repository

```bash
git clone <your-repo-url>
cd face_recognition_v1
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure

Copy the environment template and edit with your settings:

```bash
# Windows
copy env.example .env

# Linux/Mac
cp env.example .env
```

Edit `.env` with your Supabase credentials (optional for basic testing):
```env
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_KEY=your-service-role-key
```

### 5. Run

**Option A: Single camera with GUI (for testing)**
```bash
python -m src.main --single-camera entry
```

**Option B: Full API server (production)**
```bash
python -m src.api.server
```

**Option C: API-only mode (for frontend development)**
```bash
python -m src.api.server --api-only
```

## Configuration

Edit `config/config.yaml` to customize the system:

### Camera Configuration

```yaml
cameras:
  entry:
    id: "cam_entry"
    name: "Entry Camera"
    source: "0"              # Webcam index, RTSP URL, or video file
    width: 1280
    height: 720
    line:
      start: [100, 360]      # Line start point (x, y)
      end: [1180, 360]       # Line end point (x, y)
      direction: "down"      # Crossing direction = IN
    enabled: true

  exit:
    id: "cam_exit"
    name: "Exit Camera"
    source: "1"              # Second camera
    enabled: false           # Disable if not using
```

### Detection Settings

```yaml
detection:
  model: "yolov8s.pt"        # Options: yolov8n.pt, yolov8s.pt, yolov8m.pt
  confidence_threshold: 0.5
  device: "cuda:0"           # Use "cpu" if no GPU
```

### Face Recognition

```yaml
face_recognition:
  enabled: true
  similarity_threshold: 0.5  # Higher = stricter matching
  identity_db_path: "data/identities.pkl"
```

### API Server

```yaml
api:
  enabled: true
  host: "0.0.0.0"
  port: 8000
  cors_origins:
    - "http://localhost:3000"
    - "http://localhost:5173"
```

## Database Setup (Supabase)

For cloud features (historical reports, identity sync), set up Supabase:

### 1. Create Project

1. Go to [supabase.com](https://supabase.com) and create a new project
2. Note your project URL and service role key

### 2. Enable pgvector Extension

In Supabase Dashboard:
1. Go to **Database** > **Extensions**
2. Search for "vector"
3. Click **Enable**

### 3. Run Migration

1. Go to **SQL Editor** in Supabase Dashboard
2. Create new query
3. Copy contents of `database/migrations/001_initial_schema.sql`
4. Click **Run**

### 4. Configure Credentials

Add to your `.env` file:
```env
SUPABASE_URL=https://xxxxx.supabase.co
SUPABASE_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```

Enable in `config/config.yaml`:
```yaml
database:
  enabled: true
```

## API Documentation

When running the API server, access documentation at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Key Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/stats` | GET | Real-time statistics |
| `/cameras` | GET | List cameras |
| `/events` | GET | Paginated event list |
| `/events?camera_id=cam_entry&from_date=2026-01-01` | GET | Filtered events |
| `/reports/summary` | GET | Summary statistics |
| `/reports/daily` | GET | Daily breakdown |
| `/reports/hourly` | GET | Hourly breakdown |
| `/identities` | GET | List registered persons |
| `/identities` | POST | Add new person (with face image) |

### WebSocket Endpoints

| Endpoint | Description |
|----------|-------------|
| `/ws/stream/{camera_id}` | Live video stream (base64 JPEG) |
| `/ws/events` | Real-time crossing events |

### WebSocket Event Format

```json
{
  "type": "crossing",
  "event_id": "uuid",
  "camera_id": "cam_entry",
  "direction": "IN",
  "identity": "John Doe",
  "confidence": 0.85,
  "timestamp": "2026-01-17T10:30:00Z",
  "track_id": 42,
  "face_detected": true
}
```

## Enrolling Faces

### Via API

```bash
curl -X POST "http://localhost:8000/identities" \
  -F "name=John Doe" \
  -F "file=@photo.jpg" \
  -F "metadata={\"department\": \"Engineering\"}"
```

### Via Script

```bash
# From image file
python scripts/enroll_face.py --name "John Doe" --image photo.jpg

# From webcam
python scripts/enroll_face.py --name "John Doe" --webcam

# List all identities
python scripts/enroll_face.py --list
```

## Configure Crossing Line

Use the visual configuration tool:

```bash
python scripts/configure_line.py --source 0
```

Controls:
- **Left click**: Set line points (first click = start, second = end)
- **Right click**: Reset line
- **D**: Toggle direction (up/down/left/right)
- **S**: Save to config
- **Q**: Quit

## Project Structure

```
face_recognition_v1/
├── config/
│   └── config.yaml              # Main configuration
├── database/
│   ├── migrations/
│   │   └── 001_initial_schema.sql
│   └── README.md
├── src/
│   ├── api/
│   │   ├── app.py               # FastAPI application
│   │   └── server.py            # Combined server runner
│   ├── core/
│   │   ├── config.py            # Configuration management
│   │   ├── logger.py            # Logging setup
│   │   └── exceptions.py        # Custom exceptions
│   ├── database/
│   │   ├── event_logger.py      # Event persistence
│   │   ├── supabase_client.py   # Supabase wrapper
│   │   └── identity_sync.py     # Cloud sync
│   ├── detection/
│   │   ├── person_detector.py   # YOLOv8 detector
│   │   └── face_detector.py     # InsightFace detector
│   ├── tracking/
│   │   ├── byte_tracker.py      # ByteTrack implementation
│   │   ├── kalman_filter.py     # Kalman filter
│   │   └── matching.py          # Hungarian matching
│   ├── recognition/
│   │   ├── face_recognizer.py   # Face recognition pipeline
│   │   └── identity_db.py       # Local identity database
│   ├── logic/
│   │   ├── line_crossing.py     # Line crossing detection
│   │   └── geometry.py          # Geometric utilities
│   ├── video/
│   │   ├── frame_acquisition.py # Video capture
│   │   └── visualization.py     # Display rendering
│   └── main.py                  # CLI entry point
├── scripts/
│   ├── enroll_face.py           # Face enrollment utility
│   └── configure_line.py        # Line configuration tool
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yaml
│   └── entrypoint.sh
├── data/                        # Runtime data (gitignored)
├── logs/                        # Log files (gitignored)
├── requirements.txt
├── env.example
└── README.md
```

## Docker Deployment

### Build

```bash
docker build -t entrance-monitor -f docker/Dockerfile .
```

### Run with Docker Compose

```bash
cd docker
docker-compose up -d
```

### Run with GPU

```bash
docker run --gpus all \
  -e SUPABASE_URL=https://xxx.supabase.co \
  -e SUPABASE_KEY=your-key \
  -e VIDEO_SOURCE=rtsp://192.168.1.100:554/stream \
  -p 8000:8000 \
  entrance-monitor
```

## Troubleshooting

### No GPU Detected

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU mode in config.yaml
detection:
  device: "cpu"
```

### Camera Not Opening

```bash
# Test webcam
python -c "import cv2; cap = cv2.VideoCapture(0); print('Opened:', cap.isOpened())"

# Check available cameras
python -c "import cv2; [print(i, cv2.VideoCapture(i).isOpened()) for i in range(5)]"
```

### Face Recognition Not Working

1. Ensure `face_recognition.enabled: true` in config
2. Check enrolled faces: `python scripts/enroll_face.py --list`
3. Lower similarity threshold if matches are too strict

### Database Connection Issues

1. Verify Supabase credentials in `.env`
2. Check offline queue: `cat data/offline_events.json`
3. Test connection:
```bash
python -c "from src.database import SupabaseClient; c = SupabaseClient('url', 'key'); print(c.health_check())"
```

### High Memory Usage

- Reduce input resolution in config
- Use smaller YOLO model (`yolov8n.pt`)
- Disable face recognition if not needed

## Performance

| Component | Typical Latency | Hardware |
|-----------|-----------------|----------|
| Person Detection (YOLOv8s) | ~4ms | RTX 3060 |
| Tracking (ByteTrack) | ~2ms | CPU |
| Face Detection (SCRFD) | ~3ms | RTX 3060 |
| Face Recognition (ArcFace) | ~5ms | RTX 3060 |
| **Total Pipeline** | **~15-20ms** | **50+ FPS** |

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - Object detection
- [InsightFace](https://github.com/deepinsight/insightface) - Face recognition
- [ByteTrack](https://github.com/ifzhang/ByteTrack) - Multi-object tracking
- [Supabase](https://supabase.com) - Backend database
- [FastAPI](https://fastapi.tiangolo.com) - API framework

---

**Face Attendance Check** - Real-time face recognition attendance system