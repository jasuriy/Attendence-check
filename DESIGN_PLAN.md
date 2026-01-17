# Entrance Access Monitoring System - Design & Execution Plan

## Table of Contents
1. [System Architecture Overview](#1-system-architecture-overview)
2. [Technology Stack & Model Selection](#2-technology-stack--model-selection)
3. [Component Design](#3-component-design)
4. [Data Flow Pipeline](#4-data-flow-pipeline)
5. [Database Schema](#5-database-schema)
6. [Implementation Phases](#6-implementation-phases)
7. [Configuration Management](#7-configuration-management)
8. [Performance Optimization](#8-performance-optimization)
9. [Edge Cases & Challenges](#9-edge-cases--challenges)
10. [Project Structure](#10-project-structure)
11. [Testing Strategy](#11-testing-strategy)

---

## 1. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           VIDEO INPUT LAYER                                  │
│                    (RTSP Stream / Video File / USB Camera)                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         FRAME ACQUISITION MODULE                             │
│              - Frame Queue Management                                        │
│              - Frame Preprocessing (Resize, Normalize)                       │
│              - Timestamp Synchronization                                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        PERSON DETECTION MODULE                               │
│                           (YOLOv8n/YOLOv8s)                                 │
│              - Detects all persons in frame                                  │
│              - Outputs bounding boxes + confidence scores                    │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         MULTI-OBJECT TRACKER                                 │
│                            (ByteTrack)                                       │
│              - Assigns persistent track IDs                                  │
│              - Handles occlusion and re-identification                       │
│              - Maintains track history (centroid positions)                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       LINE CROSSING DETECTOR                                 │
│              - Configurable entrance line coordinates                        │
│              - Direction detection (IN/OUT) via centroid trajectory          │
│              - Debouncing to prevent double counting                         │
│              - Triggers face recognition on crossing                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                          ┌───────────┴───────────┐
                          ▼                       ▼
┌─────────────────────────────────┐  ┌─────────────────────────────────────────┐
│     FACE DETECTION MODULE       │  │         EVENT LOGGING MODULE            │
│         (RetinaFace/SCRFD)      │  │              (Supabase)                 │
│  - Detects face within person   │  │  - Logs crossing events                 │
│    bounding box                 │  │  - Stores person_id, direction,         │
│  - Handles partial occlusion    │  │    timestamp, camera_id                 │
└─────────────────────────────────┘  └─────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      FACE RECOGNITION MODULE                                 │
│                        (ArcFace/InsightFace)                                │
│              - Extracts 512-dimensional face embeddings                      │
│              - Compares against known identity database                      │
│              - Returns person identity or "Unknown"                          │
└─────────────────────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       IDENTITY DATABASE                                      │
│              - Pre-registered face embeddings                                │
│              - Person metadata (name, ID, etc.)                              │
│              - Stored in Supabase or local pickle/SQLite                     │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Technology Stack & Model Selection

### 2.1 Core Framework
| Component | Choice | Rationale |
|-----------|--------|-----------|
| Language | Python 3.10+ | Industry standard, best library support |
| Deep Learning | PyTorch / ONNX Runtime | Flexibility + deployment optimization |
| Video Processing | OpenCV | Robust, fast, universal support |

### 2.2 Person Detection Models

**Recommended: YOLOv8** (Ultralytics)

| Variant | Input Size | Speed (RTX 3060) | mAP | Use Case |
|---------|------------|------------------|-----|----------|
| YOLOv8n | 640x640 | ~2ms | 37.3 | Edge devices, high FPS |
| YOLOv8s | 640x640 | ~4ms | 44.9 | Balanced performance |
| YOLOv8m | 640x640 | ~8ms | 50.2 | High accuracy needs |

**Decision:** Start with **YOLOv8s** for balance. Switch to YOLOv8n if FPS is insufficient.

**Alternative:** YOLOX-s (similar performance, Apache 2.0 license)

### 2.3 Multi-Object Tracker

**Recommended: ByteTrack**

| Tracker | MOTA | IDF1 | Speed | Complexity |
|---------|------|------|-------|------------|
| ByteTrack | 80.3 | 77.3 | Fast | Low |
| DeepSORT | 75.4 | 73.1 | Medium | Medium (needs ReID) |
| OC-SORT | 78.0 | 77.5 | Fast | Low |
| BoT-SORT | 80.5 | 80.2 | Medium | Medium |

**Decision:** Use **ByteTrack** - no ReID model needed, handles low-confidence detections well, excellent for crowded scenes.

**Why not DeepSORT?** Requires additional ReID model, slower, diminishing returns for entrance monitoring where people are visible for extended periods.

### 2.4 Face Detection Models

**Recommended: SCRFD (Sample and Computation Redistribution for Face Detection)**

| Model | mAP (WiderFace Hard) | Speed | Size |
|-------|----------------------|-------|------|
| SCRFD-500M | 80.7 | 2.5ms | 0.5M params |
| SCRFD-2.5G | 93.8 | 3.5ms | 2.5M params |
| RetinaFace-R50 | 94.9 | 15ms | 27M params |

**Decision:** Use **SCRFD-2.5G** via InsightFace library - excellent speed/accuracy tradeoff.

### 2.5 Face Recognition Models

**Recommended: ArcFace (via InsightFace)**

| Model | LFW Accuracy | Speed | Embedding Dim |
|-------|--------------|-------|---------------|
| ArcFace-R50 | 99.83% | 5ms | 512 |
| ArcFace-R100 | 99.86% | 8ms | 512 |
| MobileFaceNet | 99.50% | 1ms | 128 |

**Decision:** Use **ArcFace-R50** (buffalo_l model from InsightFace) - production-proven, excellent accuracy.

### 2.6 Database & Backend

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Database | Supabase (PostgreSQL) | Managed, real-time, REST API |
| Local Cache | SQLite | Offline fallback, embedding storage |
| Queue | Python Queue / Redis | Buffer for async DB writes |

### 2.7 Dependencies Summary

```
# Core
opencv-python>=4.8.0
numpy>=1.24.0
torch>=2.0.0  # or onnxruntime-gpu for deployment

# Detection & Recognition
ultralytics>=8.0.0  # YOLOv8
insightface>=0.7.3  # SCRFD + ArcFace
onnxruntime-gpu>=1.16.0  # Inference optimization

# Tracking
# ByteTrack - will be implemented as module (no pip package needed)
lap>=0.4.0  # Linear assignment for tracking
scipy>=1.10.0  # For Kalman filter

# Database
supabase>=2.0.0
python-dotenv>=1.0.0

# Utilities
pyyaml>=6.0.0  # Configuration
loguru>=0.7.0  # Logging
```

---

## 3. Component Design

### 3.1 Frame Acquisition Module

```python
class FrameAcquisition:
    """
    Handles video stream input with buffering.

    Responsibilities:
    - Connect to RTSP/video source
    - Maintain frame queue to prevent blocking
    - Add precise timestamps to each frame
    - Handle reconnection on stream failure
    """

    Attributes:
        source: str  # RTSP URL or video path
        queue: Queue  # Frame buffer (max 2-3 frames to prevent lag)
        fps: float  # Source FPS for timing

    Methods:
        start() -> None  # Start acquisition thread
        read() -> Tuple[bool, np.ndarray, float]  # Get frame + timestamp
        stop() -> None  # Cleanup
        reconnect() -> bool  # Handle stream failures
```

**Key Design Decisions:**
- Queue size of 2-3 frames prevents memory bloat while handling brief processing delays
- Dedicated thread for acquisition prevents frame drops
- Timestamp captured at acquisition time (not processing time) for accuracy

### 3.2 Person Detector Module

```python
class PersonDetector:
    """
    YOLOv8-based person detection.

    Responsibilities:
    - Load and manage YOLO model
    - Filter detections to 'person' class only
    - Apply confidence thresholding
    - Return standardized detection format
    """

    Attributes:
        model: YOLO  # Ultralytics YOLO instance
        confidence_threshold: float  # Default 0.5
        device: str  # 'cuda:0' or 'cpu'

    Methods:
        detect(frame: np.ndarray) -> List[Detection]

    Detection = namedtuple('Detection', ['bbox', 'confidence', 'class_id'])
    # bbox format: [x1, y1, x2, y2] (top-left, bottom-right)
```

### 3.3 ByteTrack Tracker Module

```python
class ByteTracker:
    """
    Multi-object tracker maintaining persistent IDs.

    Responsibilities:
    - Associate detections across frames
    - Maintain Kalman filter for each track
    - Handle track creation, update, and deletion
    - Store centroid history for line crossing detection
    """

    Attributes:
        tracks: Dict[int, Track]  # Active tracks
        track_id_counter: int  # Global ID counter
        max_age: int  # Frames before track deletion (default: 30)
        min_hits: int  # Detections before track confirmation (default: 3)

    Track:
        id: int
        bbox: List[float]
        centroid_history: Deque[Tuple[float, float]]  # Last N positions
        age: int  # Frames since last detection
        hits: int  # Total successful associations
        state: str  # 'tentative', 'confirmed', 'deleted'

    Methods:
        update(detections: List[Detection]) -> List[Track]
```

**ByteTrack Algorithm Summary:**
1. Split detections into high-confidence (>0.5) and low-confidence (0.1-0.5)
2. First association: Match high-conf detections with existing tracks using IoU
3. Second association: Match low-conf detections with unmatched tracks
4. Create new tracks for unmatched high-conf detections
5. Mark tracks as deleted if unmatched for `max_age` frames

### 3.4 Line Crossing Detector

```python
class LineCrossingDetector:
    """
    Detects when tracked persons cross a defined line.

    Responsibilities:
    - Store entrance line configuration
    - Detect line crossings using centroid trajectory
    - Determine crossing direction (IN/OUT)
    - Debounce to prevent double counting
    """

    Attributes:
        line_start: Tuple[int, int]  # (x1, y1)
        line_end: Tuple[int, int]  # (x2, y2)
        in_direction: str  # 'up', 'down', 'left', 'right'
        crossed_ids: Set[int]  # Track IDs that already crossed
        cooldown_frames: int  # Frames before same ID can cross again

    Methods:
        check_crossing(track: Track) -> Optional[CrossingEvent]

    CrossingEvent:
        track_id: int
        direction: str  # 'IN' or 'OUT'
        timestamp: float
        bbox: List[float]  # Person bbox at crossing time
```

**Line Crossing Algorithm:**
```
1. Get last 2 centroid positions from track history
2. Check if line segment intersects with movement vector
3. If intersection:
   a. Determine direction using cross product sign
   b. Check if track_id in cooldown
   c. If not in cooldown, emit CrossingEvent and add to cooldown
4. Remove track_id from cooldown after N frames
```

### 3.5 Face Detection Module

```python
class FaceDetector:
    """
    SCRFD-based face detection within person bounding boxes.

    Responsibilities:
    - Detect faces within cropped person regions
    - Handle multiple faces (take largest/most central)
    - Return face bounding box and landmarks
    """

    Attributes:
        model: insightface.app.FaceAnalysis
        detection_threshold: float  # Default 0.5

    Methods:
        detect_in_region(
            frame: np.ndarray,
            person_bbox: List[float]
        ) -> Optional[FaceDetection]

    FaceDetection:
        bbox: List[float]  # Face bbox in original frame coordinates
        landmarks: np.ndarray  # 5 facial landmarks
        confidence: float
```

### 3.6 Face Recognition Module

```python
class FaceRecognizer:
    """
    ArcFace-based face recognition.

    Responsibilities:
    - Extract face embeddings
    - Compare against known identity database
    - Return identity or 'Unknown'
    - Handle embedding caching for efficiency
    """

    Attributes:
        model: insightface.model_zoo.ArcFaceONNX
        identity_db: IdentityDatabase
        similarity_threshold: float  # Default 0.4 (cosine similarity)

    Methods:
        get_embedding(face_img: np.ndarray, landmarks: np.ndarray) -> np.ndarray
        recognize(embedding: np.ndarray) -> Tuple[str, float]  # (name, confidence)

    IdentityDatabase:
        embeddings: np.ndarray  # Shape: (N, 512)
        names: List[str]
        metadata: Dict[str, Any]

        Methods:
            add_identity(name: str, embedding: np.ndarray) -> None
            search(embedding: np.ndarray, threshold: float) -> Tuple[str, float]
            save(path: str) -> None
            load(path: str) -> None
```

**Recognition Pipeline:**
```
1. Receive cropped face image + landmarks
2. Align face using landmarks (InsightFace handles this)
3. Extract 512-dim embedding
4. Compute cosine similarity with all known embeddings
5. If max_similarity > threshold: return matched identity
6. Else: return "Unknown"
```

### 3.7 Event Logger (Supabase Integration)

```python
class EventLogger:
    """
    Handles event persistence to Supabase.

    Responsibilities:
    - Buffer events for batch writing
    - Handle network failures gracefully
    - Provide offline fallback
    - Async write to prevent blocking main loop
    """

    Attributes:
        supabase_client: Client
        event_queue: Queue
        batch_size: int  # Default 10
        flush_interval: float  # Seconds, default 5.0

    Methods:
        log_event(event: CrossingEvent, identity: str, confidence: float) -> None
        flush() -> None  # Force write buffered events
        start_background_worker() -> None

    Event Schema:
        id: UUID (auto-generated)
        person_id: str  # Recognized identity or "Unknown_<track_id>"
        track_id: int  # Internal tracking ID
        direction: str  # 'IN' or 'OUT'
        timestamp: datetime
        camera_id: str
        confidence: float
        face_detected: bool
        created_at: datetime (auto)
```

---

## 4. Data Flow Pipeline

### 4.1 Main Processing Loop

```python
def main_loop():
    while running:
        # 1. Acquire frame
        success, frame, timestamp = frame_acquisition.read()
        if not success:
            continue

        # 2. Detect persons
        detections = person_detector.detect(frame)

        # 3. Update tracker
        tracks = tracker.update(detections)

        # 4. Check line crossings
        for track in tracks:
            crossing = line_detector.check_crossing(track)

            if crossing:
                # 5. Detect face in person region
                face = face_detector.detect_in_region(frame, track.bbox)

                if face:
                    # 6. Recognize face
                    embedding = face_recognizer.get_embedding(frame, face)
                    identity, confidence = face_recognizer.recognize(embedding)
                else:
                    identity = f"Unknown_{track.id}"
                    confidence = 0.0

                # 7. Log event
                event_logger.log_event(
                    crossing=crossing,
                    identity=identity,
                    confidence=confidence
                )

        # 8. Visualization (optional)
        if visualize:
            draw_annotations(frame, tracks, line_detector.line)
            cv2.imshow("Monitor", frame)
```

### 4.2 Face Recognition Timing Strategy

**Challenge:** Face recognition is computationally expensive. Running it every frame is wasteful.

**Solution:** Multi-frame face capture with best-shot selection

```
When crossing detected:
    1. Start face capture window (e.g., 10 frames before/after crossing)
    2. Collect all face detections in window
    3. Select best face based on:
       - Face size (larger = better)
       - Face angle (frontal = better, from landmarks)
       - Detection confidence
    4. Run recognition on best face only
    5. Cache result for track_id
```

### 4.3 Thread Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      MAIN THREAD                                 │
│  - Orchestrates pipeline                                         │
│  - Detection, tracking, line crossing                           │
│  - Visualization                                                 │
└─────────────────────────────────────────────────────────────────┘
         │                    │                    │
         ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│ ACQUISITION     │  │ FACE RECOGNITION│  │ DATABASE WRITER │
│ THREAD          │  │ THREAD          │  │ THREAD          │
│                 │  │                 │  │                 │
│ - Reads frames  │  │ - Processes     │  │ - Batches events│
│ - Fills queue   │  │   face queue    │  │ - Writes to     │
│ - Handles RTSP  │  │ - Returns       │  │   Supabase      │
│   reconnection  │  │   identities    │  │ - Handles       │
│                 │  │                 │  │   failures      │
└─────────────────┘  └─────────────────┘  └─────────────────┘
```

---

## 5. Database Schema

### 5.1 Supabase Tables

```sql
-- Table: crossing_events
CREATE TABLE crossing_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id VARCHAR(100) NOT NULL,
    track_id INTEGER NOT NULL,
    direction VARCHAR(10) NOT NULL CHECK (direction IN ('IN', 'OUT')),
    timestamp TIMESTAMPTZ NOT NULL,
    camera_id VARCHAR(50) NOT NULL,
    confidence FLOAT DEFAULT 0.0,
    face_detected BOOLEAN DEFAULT FALSE,
    embedding_id UUID REFERENCES known_identities(id),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Indexes for common queries
CREATE INDEX idx_crossing_events_timestamp ON crossing_events(timestamp);
CREATE INDEX idx_crossing_events_person_id ON crossing_events(person_id);
CREATE INDEX idx_crossing_events_camera_id ON crossing_events(camera_id);
CREATE INDEX idx_crossing_events_direction ON crossing_events(direction);

-- Table: known_identities
CREATE TABLE known_identities (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(100) NOT NULL UNIQUE,
    embedding VECTOR(512),  -- pgvector extension for similarity search
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Enable pgvector extension (run once)
CREATE EXTENSION IF NOT EXISTS vector;

-- Index for fast similarity search
CREATE INDEX idx_identities_embedding ON known_identities
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- Table: cameras
CREATE TABLE cameras (
    id VARCHAR(50) PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    rtsp_url TEXT,
    location VARCHAR(200),
    line_config JSONB NOT NULL,  -- {"start": [x1,y1], "end": [x2,y2], "in_direction": "down"}
    active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Table: daily_statistics (for dashboard)
CREATE TABLE daily_statistics (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    date DATE NOT NULL,
    camera_id VARCHAR(50) REFERENCES cameras(id),
    total_in INTEGER DEFAULT 0,
    total_out INTEGER DEFAULT 0,
    unique_persons INTEGER DEFAULT 0,
    unknown_count INTEGER DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(date, camera_id)
);
```

### 5.2 Local Identity Database (Fallback/Cache)

```python
# Structure for local pickle/SQLite storage
identity_db = {
    "embeddings": np.ndarray,  # Shape (N, 512), dtype float32
    "names": ["Person A", "Person B", ...],
    "metadata": {
        "Person A": {"department": "Engineering", "access_level": 2},
        ...
    },
    "version": "1.0",
    "created_at": "2024-01-01T00:00:00Z"
}
```

---

## 6. Implementation Phases

### Phase 1: Core Infrastructure (Foundation)
**Goal:** Basic video processing and person detection working

| Step | Task | Output |
|------|------|--------|
| 1.1 | Set up project structure and virtual environment | Project skeleton |
| 1.2 | Implement configuration management (YAML loader) | `config.py`, `config.yaml` |
| 1.3 | Implement FrameAcquisition class with threading | `frame_acquisition.py` |
| 1.4 | Implement PersonDetector with YOLOv8 | `person_detector.py` |
| 1.5 | Create visualization utilities | `visualization.py` |
| 1.6 | Integration test: Video → Detection → Display | Working demo |

**Deliverable:** Script that shows video with person bounding boxes

### Phase 2: Tracking System
**Goal:** Persistent track IDs across frames

| Step | Task | Output |
|------|------|--------|
| 2.1 | Implement Kalman filter for motion prediction | `kalman_filter.py` |
| 2.2 | Implement Hungarian algorithm matching | `matching.py` |
| 2.3 | Implement ByteTrack algorithm | `byte_tracker.py` |
| 2.4 | Add centroid history to tracks | Track class update |
| 2.5 | Integration test: Detection → Tracking → Display | Track IDs visible |

**Deliverable:** Video showing consistent track IDs on persons

### Phase 3: Line Crossing Detection
**Goal:** Detect and classify entrance crossings

| Step | Task | Output |
|------|------|--------|
| 3.1 | Implement line-segment intersection algorithm | `geometry.py` |
| 3.2 | Implement direction detection | `line_crossing.py` |
| 3.3 | Add debouncing/cooldown logic | Anti-duplicate logic |
| 3.4 | Create line configuration UI/tool | Config tool |
| 3.5 | Integration test: Track crossing triggers event | Console logs crossings |

**Deliverable:** System logging IN/OUT events with timestamps

### Phase 4: Face Detection & Recognition
**Goal:** Identify persons crossing the line

| Step | Task | Output |
|------|------|--------|
| 4.1 | Integrate InsightFace for face detection | `face_detector.py` |
| 4.2 | Implement face embedding extraction | `face_recognizer.py` |
| 4.3 | Implement identity database (local storage) | `identity_db.py` |
| 4.4 | Implement similarity search | Recognition logic |
| 4.5 | Create identity enrollment script | `enroll_face.py` |
| 4.6 | Implement best-shot selection | Multi-frame capture |
| 4.7 | Link recognition to crossing events | Full pipeline |

**Deliverable:** System identifying known persons at crossing

### Phase 5: Database Integration
**Goal:** Persist all events to Supabase

| Step | Task | Output |
|------|------|--------|
| 5.1 | Set up Supabase project and tables | Database schema |
| 5.2 | Implement Supabase client wrapper | `database.py` |
| 5.3 | Implement async event writer | Background writer |
| 5.4 | Add offline queue/retry logic | Resilience |
| 5.5 | Sync local identity DB with Supabase | Bidirectional sync |
| 5.6 | Integration test: Full pipeline → DB | Events in Supabase |

**Deliverable:** Events appearing in Supabase dashboard

### Phase 6: Production Hardening
**Goal:** Deployment-ready, robust system

| Step | Task | Output |
|------|------|--------|
| 6.1 | Add comprehensive logging (Loguru) | Log files |
| 6.2 | Implement graceful shutdown handling | Signal handlers |
| 6.3 | Add health check endpoint | HTTP health check |
| 6.4 | Create Docker configuration | `Dockerfile`, `docker-compose.yaml` |
| 6.5 | Performance profiling and optimization | Optimized code |
| 6.6 | Create systemd service file | `entrance-monitor.service` |
| 6.7 | Write deployment documentation | `DEPLOYMENT.md` |

**Deliverable:** Deployable Docker image with documentation

### Phase 7: Testing & Validation
**Goal:** Verified, reliable system

| Step | Task | Output |
|------|------|--------|
| 7.1 | Unit tests for core modules | `tests/` directory |
| 7.2 | Integration tests | End-to-end tests |
| 7.3 | Performance benchmarks | FPS metrics |
| 7.4 | Edge case testing | Robustness verification |
| 7.5 | Create demo script | `demo.py` |

**Deliverable:** Test suite and demo script

---

## 7. Configuration Management

### 7.1 Main Configuration File

```yaml
# config.yaml

# Video source configuration
video:
  source: "rtsp://192.168.1.100:554/stream1"  # or path to video file
  # source: "data/test_video.mp4"
  width: 1920
  height: 1080
  fps: 30  # Expected FPS (for timing calculations)
  buffer_size: 3  # Frame queue size

# Camera identification
camera:
  id: "entrance_main"
  name: "Main Entrance Camera"
  location: "Building A, Front Door"

# Person detection settings
detection:
  model: "yolov8s.pt"  # yolov8n.pt, yolov8s.pt, yolov8m.pt
  confidence_threshold: 0.5
  nms_threshold: 0.45
  device: "cuda:0"  # or "cpu"
  input_size: 640  # Model input size

# Tracking settings
tracking:
  max_age: 30  # Frames before track deletion
  min_hits: 3  # Detections before track confirmation
  iou_threshold: 0.3  # For association
  high_threshold: 0.5  # High confidence detection threshold
  low_threshold: 0.1  # Low confidence threshold

# Line crossing settings
line_crossing:
  start: [100, 400]  # [x, y] - line start point
  end: [1820, 400]   # [x, y] - line end point
  in_direction: "down"  # Direction considered as "IN": up, down, left, right
  cooldown_frames: 60  # Frames before same track can cross again

# Face detection settings
face_detection:
  enabled: true
  model: "buffalo_l"  # InsightFace model pack
  detection_threshold: 0.5
  capture_window: 15  # Frames to capture face around crossing

# Face recognition settings
face_recognition:
  enabled: true
  similarity_threshold: 0.4  # Cosine similarity (0.0-1.0)
  identity_db_path: "data/identities.pkl"
  unknown_prefix: "Unknown"

# Supabase configuration
database:
  enabled: true
  supabase_url: "${SUPABASE_URL}"  # From environment
  supabase_key: "${SUPABASE_KEY}"  # From environment
  batch_size: 10
  flush_interval: 5.0  # Seconds
  retry_attempts: 3
  offline_queue_path: "data/offline_events.json"

# Logging settings
logging:
  level: "INFO"  # DEBUG, INFO, WARNING, ERROR
  file: "logs/entrance_monitor.log"
  rotation: "10 MB"
  retention: "7 days"

# Visualization (for debugging/demo)
visualization:
  enabled: true
  show_tracks: true
  show_line: true
  show_fps: true
  window_name: "Entrance Monitor"
  output_video: null  # Path to save output video, or null
```

### 7.2 Environment Variables

```bash
# .env file (never commit to git)

SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-service-role-key

# Optional overrides
CUDA_VISIBLE_DEVICES=0
LOG_LEVEL=INFO
```

---

## 8. Performance Optimization

### 8.1 Target Performance Metrics

| Metric | Target | Measurement |
|--------|--------|-------------|
| FPS | >= 25 FPS | Frames processed per second |
| Detection Latency | < 40ms | Time for YOLO inference |
| Tracking Latency | < 5ms | Time for ByteTrack update |
| Face Detection | < 20ms | Per-person face detection |
| Face Recognition | < 30ms | Embedding extraction + matching |
| Total Frame Time | < 50ms | End-to-end processing |

### 8.2 Optimization Strategies

**1. Model Optimization**
```python
# Use ONNX Runtime with TensorRT EP for NVIDIA GPUs
import onnxruntime as ort

providers = [
    ('TensorrtExecutionProvider', {
        'device_id': 0,
        'trt_max_workspace_size': 2 * 1024 * 1024 * 1024,  # 2GB
        'trt_fp16_enable': True,
    }),
    ('CUDAExecutionProvider', {
        'device_id': 0,
    }),
    'CPUExecutionProvider',
]

session = ort.InferenceSession("model.onnx", providers=providers)
```

**2. Batch Processing (if needed)**
```python
# For multiple cameras, batch detections
frames_batch = [frame1, frame2, frame3]
results = detector.detect_batch(frames_batch)
```

**3. ROI Processing**
```python
# Only run face detection in person bounding box, not full frame
person_crop = frame[y1:y2, x1:x2]
face = face_detector.detect(person_crop)
```

**4. Async Database Writes**
```python
# Never block main loop for database operations
event_queue.put(event)  # Non-blocking
# Background thread handles actual writes
```

**5. Frame Skipping (only if necessary, with caveats)**
```python
# If FPS cannot be maintained, skip detection but not tracking
if frame_count % 2 == 0:  # Detect every other frame
    detections = detector.detect(frame)
else:
    detections = []  # Tracker still updates with predictions
tracks = tracker.update(detections)
```

### 8.3 Memory Management

```python
# Pre-allocate buffers where possible
frame_buffer = np.zeros((1080, 1920, 3), dtype=np.uint8)

# Limit centroid history size
MAX_HISTORY = 30
track.centroid_history = deque(maxlen=MAX_HISTORY)

# Clear old tracks periodically
tracker.cleanup_deleted_tracks()

# Use float16 for embeddings to save memory
embeddings = embeddings.astype(np.float16)
```

---

## 9. Edge Cases & Challenges

### 9.1 Tracking Challenges

| Challenge | Solution |
|-----------|----------|
| Occlusion (person behind person) | ByteTrack's low-confidence matching handles this |
| Fast movement | Increase Kalman filter velocity variance |
| Person splits into two tracks | Decrease IoU threshold, add ReID if persistent |
| Ghost tracks (false detections) | Increase `min_hits` threshold |
| ID switch at crossing | Cache identity before crossing point |

### 9.2 Face Recognition Challenges

| Challenge | Solution |
|-----------|----------|
| Face not visible at crossing | Capture face before/after crossing window |
| Partial face (mask, angle) | Lower confidence for these cases, log as "Unknown" |
| Multiple faces in bbox | Take largest face, or most central |
| Same person, different lighting | Use robust model (ArcFace), augment enrollment |
| Twins / similar faces | Lower similarity threshold or add secondary verification |

### 9.3 Line Crossing Challenges

| Challenge | Solution |
|-----------|----------|
| Lingering at line | Require clear directional movement |
| Back-and-forth at line | Cooldown period per track_id |
| Multiple crossings (in/out/in) | Track state machine: OUTSIDE → CROSSING → INSIDE |
| Curved walking path | Use centroid history, not just last 2 points |

### 9.4 System Challenges

| Challenge | Solution |
|-----------|----------|
| RTSP stream disconnection | Auto-reconnect with exponential backoff |
| Database unavailable | Local queue with retry, offline mode |
| GPU memory exhaustion | Monitor memory, reduce batch size dynamically |
| Processing slower than FPS | Frame dropping with timestamp preservation |

---

## 10. Project Structure

```
face_recognition_v1/
├── CLAUDE.md                  # AI assistant instructions
├── DESIGN_PLAN.md            # This document
├── README.md                  # User documentation
├── DEPLOYMENT.md              # Deployment guide
│
├── config/
│   ├── config.yaml            # Main configuration
│   ├── config.example.yaml    # Example config (committed)
│   └── cameras/               # Per-camera configs (optional)
│       └── entrance_main.yaml
│
├── src/
│   ├── __init__.py
│   ├── main.py                # Application entry point
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py          # Configuration loader
│   │   ├── logger.py          # Logging setup
│   │   └── exceptions.py      # Custom exceptions
│   │
│   ├── video/
│   │   ├── __init__.py
│   │   ├── frame_acquisition.py
│   │   └── visualization.py
│   │
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── person_detector.py
│   │   └── face_detector.py
│   │
│   ├── tracking/
│   │   ├── __init__.py
│   │   ├── byte_tracker.py
│   │   ├── kalman_filter.py
│   │   └── matching.py
│   │
│   ├── recognition/
│   │   ├── __init__.py
│   │   ├── face_recognizer.py
│   │   └── identity_db.py
│   │
│   ├── logic/
│   │   ├── __init__.py
│   │   ├── line_crossing.py
│   │   └── geometry.py
│   │
│   └── database/
│       ├── __init__.py
│       ├── supabase_client.py
│       ├── event_logger.py
│       └── schemas.py
│
├── scripts/
│   ├── enroll_face.py         # Add person to identity database
│   ├── configure_line.py      # Visual tool to set crossing line
│   ├── export_events.py       # Export events from database
│   └── benchmark.py           # Performance testing
│
├── tests/
│   ├── __init__.py
│   ├── test_detector.py
│   ├── test_tracker.py
│   ├── test_line_crossing.py
│   ├── test_recognition.py
│   └── test_integration.py
│
├── data/
│   ├── .gitkeep
│   ├── identities.pkl         # Local identity database (gitignored)
│   └── models/                # Downloaded models (gitignored)
│       ├── yolov8s.pt
│       └── buffalo_l/
│
├── logs/                      # Log files (gitignored)
│   └── .gitkeep
│
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yaml
│   └── entrypoint.sh
│
├── requirements.txt           # Production dependencies
├── requirements-dev.txt       # Development dependencies
├── .env.example              # Environment template
├── .gitignore
└── pyproject.toml            # Project metadata
```

---

## 11. Testing Strategy

### 11.1 Unit Tests

```python
# tests/test_line_crossing.py
def test_line_crossing_detection():
    detector = LineCrossingDetector(
        line_start=(0, 100),
        line_end=(200, 100),
        in_direction="down"
    )

    # Simulate track moving downward across line
    track = MockTrack(id=1, centroid_history=[(100, 80), (100, 120)])

    result = detector.check_crossing(track)

    assert result is not None
    assert result.direction == "IN"
    assert result.track_id == 1

def test_no_crossing_parallel_movement():
    detector = LineCrossingDetector(...)
    track = MockTrack(id=1, centroid_history=[(50, 80), (150, 80)])  # Parallel to line

    result = detector.check_crossing(track)
    assert result is None
```

### 11.2 Integration Tests

```python
# tests/test_integration.py
def test_full_pipeline_with_test_video():
    """Process test video and verify expected crossings."""
    config = load_config("config/test_config.yaml")
    pipeline = EntranceMonitor(config)

    events = pipeline.process_video("data/test_videos/crossing_test.mp4")

    # Test video has 3 known crossings: 2 IN, 1 OUT
    assert len(events) == 3
    assert sum(1 for e in events if e.direction == "IN") == 2
    assert sum(1 for e in events if e.direction == "OUT") == 1
```

### 11.3 Performance Benchmarks

```python
# scripts/benchmark.py
def benchmark_detection():
    detector = PersonDetector(model="yolov8s.pt", device="cuda:0")

    frame = cv2.imread("test_frame.jpg")

    # Warmup
    for _ in range(10):
        detector.detect(frame)

    # Benchmark
    times = []
    for _ in range(100):
        start = time.perf_counter()
        detector.detect(frame)
        times.append(time.perf_counter() - start)

    print(f"Detection: {np.mean(times)*1000:.2f}ms ± {np.std(times)*1000:.2f}ms")
```

---

## Summary: Execution Order

1. **Phase 1**: Core Infrastructure → Video + Detection working
2. **Phase 2**: Tracking → Persistent IDs
3. **Phase 3**: Line Crossing → IN/OUT events
4. **Phase 4**: Face Recognition → Identity assignment
5. **Phase 5**: Database → Supabase persistence
6. **Phase 6**: Production Hardening → Docker, logging, resilience
7. **Phase 7**: Testing → Validation and demo

Each phase builds on the previous, allowing for incremental testing and validation.

---

## Next Steps

Ready to begin **Phase 1: Core Infrastructure**. Start with:
1. Creating the project structure
2. Setting up the configuration system
3. Implementing frame acquisition

Confirm to proceed with Phase 1 implementation.
