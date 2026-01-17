# Deployment Guide

This document covers deployment options for Face Attendance Check.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Local Deployment](#local-deployment)
3. [Docker Deployment](#docker-deployment)
4. [Production Deployment](#production-deployment)
5. [Monitoring & Health Checks](#monitoring--health-checks)
6. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 4 cores | 8+ cores |
| RAM | 8 GB | 16 GB |
| GPU | - | NVIDIA GTX 1060+ (6GB VRAM) |
| Storage | 10 GB | 50 GB (for logs/data) |

### Software Requirements

- Python 3.10+ (local deployment)
- Docker 20.10+ with Docker Compose (container deployment)
- NVIDIA Container Toolkit (for GPU in Docker)
- CUDA 11.8+ (for GPU acceleration)

---

## Local Deployment

### 1. Setup Environment

```bash
# Clone repository
cd face_recognition_v1

# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure

```bash
# Edit configuration
notepad config/config.yaml  # Windows
nano config/config.yaml     # Linux

# Or use visual line configuration
python scripts/configure_line.py --source 0
```

### 3. Setup Database (Optional)

```bash
# Copy environment template
cp env.example .env

# Edit with your Supabase credentials
notepad .env  # Windows
nano .env     # Linux
```

### 4. Run

```bash
# With display
python -m src.main

# Headless (no GUI)
python -m src.main --no-display

# Custom video source
python -m src.main --source rtsp://192.168.1.100:554/stream1
```

### 5. Run as Background Service (Linux)

Create systemd service file `/etc/systemd/system/entrance-monitor.service`:

```ini
[Unit]
Description=Entrance Monitoring System
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/face_recognition_v1
Environment="PATH=/path/to/face_recognition_v1/venv/bin"
ExecStart=/path/to/face_recognition_v1/venv/bin/python -m src.main --no-display
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable entrance-monitor
sudo systemctl start entrance-monitor

# Check status
sudo systemctl status entrance-monitor

# View logs
sudo journalctl -u entrance-monitor -f
```

---

## Docker Deployment

### 1. Build Image

```bash
cd face_recognition_v1

# Build with default settings
docker build -t entrance-monitor -f docker/Dockerfile .

# Build with specific platform
docker build --platform linux/amd64 -t entrance-monitor -f docker/Dockerfile .
```

### 2. Run with Docker Compose (Recommended)

```bash
cd docker

# Create .env file with your settings
cp ../env.example .env
# Edit .env with SUPABASE_URL, SUPABASE_KEY, VIDEO_SOURCE

# Start services
docker-compose up -d

# View logs
docker-compose logs -f entrance-monitor

# Stop services
docker-compose down
```

### 3. Run with Docker CLI

```bash
# Basic run (CPU only)
docker run -d \
  --name entrance-monitor \
  -v $(pwd)/config:/app/config:ro \
  -v entrance-data:/app/data \
  -p 8080:8080 \
  entrance-monitor

# With GPU
docker run -d \
  --name entrance-monitor \
  --gpus all \
  -v $(pwd)/config:/app/config:ro \
  -v entrance-data:/app/data \
  -p 8080:8080 \
  entrance-monitor

# With RTSP stream
docker run -d \
  --name entrance-monitor \
  --gpus all \
  -e VIDEO_SOURCE=rtsp://192.168.1.100:554/stream1 \
  -e SUPABASE_URL=https://xxx.supabase.co \
  -e SUPABASE_KEY=your-key \
  -v entrance-data:/app/data \
  -p 8080:8080 \
  entrance-monitor
```

### 4. GPU Setup for Docker

Install NVIDIA Container Toolkit:

```bash
# Ubuntu/Debian
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# Test GPU access
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu22.04 nvidia-smi
```

---

## Production Deployment

### Architecture Overview

```
                    ┌─────────────────┐
                    │  Load Balancer  │
                    │  (nginx/HAProxy)│
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
        ┌─────▼─────┐  ┌─────▼─────┐  ┌─────▼─────┐
        │  Camera 1 │  │  Camera 2 │  │  Camera N │
        │  Monitor  │  │  Monitor  │  │  Monitor  │
        └─────┬─────┘  └─────┬─────┘  └─────┬─────┘
              │              │              │
              └──────────────┼──────────────┘
                             │
                    ┌────────▼────────┐
                    │    Supabase     │
                    │   (PostgreSQL)  │
                    └─────────────────┘
```

### Multi-Camera Setup

Create `docker-compose.prod.yaml`:

```yaml
version: '3.8'

services:
  camera-entrance-main:
    extends:
      file: docker-compose.yaml
      service: entrance-monitor
    environment:
      - VIDEO_SOURCE=rtsp://192.168.1.101:554/stream
      - CAMERA_ID=entrance_main
    ports:
      - "8081:8080"

  camera-entrance-back:
    extends:
      file: docker-compose.yaml
      service: entrance-monitor
    environment:
      - VIDEO_SOURCE=rtsp://192.168.1.102:554/stream
      - CAMERA_ID=entrance_back
    ports:
      - "8082:8080"

  camera-exit:
    extends:
      file: docker-compose.yaml
      service: entrance-monitor
    environment:
      - VIDEO_SOURCE=rtsp://192.168.1.103:554/stream
      - CAMERA_ID=exit_main
    ports:
      - "8083:8080"
```

Run with:

```bash
docker-compose -f docker-compose.yaml -f docker-compose.prod.yaml up -d
```

### Security Considerations

1. **Network Isolation**: Run containers in isolated network
2. **Secrets Management**: Use Docker secrets or Kubernetes secrets
3. **Read-only Filesystem**: Mount config as read-only
4. **Non-root User**: Container runs as non-root by default
5. **Resource Limits**: Set CPU/memory limits in compose file

```yaml
services:
  entrance-monitor:
    deploy:
      resources:
        limits:
          cpus: '4'
          memory: 8G
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

---

## Monitoring & Health Checks

### Health Check Endpoint

The application exposes a health check endpoint on port 8080:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Returns 200 if healthy |
| `/status` | GET | Returns JSON with system status |
| `/metrics` | GET | Prometheus-format metrics |

### Example Responses

```bash
# Health check
curl http://localhost:8080/health
# Response: {"status": "healthy"}

# Detailed status
curl http://localhost:8080/status
# Response:
{
  "status": "running",
  "uptime_seconds": 3600,
  "fps": 28.5,
  "counts": {"in": 150, "out": 142},
  "events_logged": 292,
  "events_pending": 0,
  "gpu_available": true
}
```

### Prometheus Integration

Add to `prometheus.yml`:

```yaml
scrape_configs:
  - job_name: 'entrance-monitor'
    static_configs:
      - targets: ['entrance-monitor:8080']
    metrics_path: /metrics
```

### Log Aggregation

Logs are written to:
- Container stdout (captured by Docker)
- `/app/logs/entrance_monitor.log` (rotated)

For centralized logging, use:

```yaml
services:
  entrance-monitor:
    logging:
      driver: "fluentd"
      options:
        fluentd-address: "localhost:24224"
        tag: "entrance-monitor"
```

---

## Troubleshooting

### Container Won't Start

```bash
# Check logs
docker logs entrance-monitor

# Common issues:
# - GPU not available: Remove --gpus flag or install nvidia-container-toolkit
# - Port in use: Change port mapping
# - Permission denied: Check volume permissions
```

### No Video Feed

```bash
# Test RTSP stream
docker run --rm \
  entrance-monitor \
  python -c "import cv2; print(cv2.VideoCapture('rtsp://...').isOpened())"

# Common issues:
# - Firewall blocking RTSP port (554)
# - Incorrect credentials in RTSP URL
# - Network isolation in Docker
```

### High CPU/Memory Usage

```bash
# Monitor resources
docker stats entrance-monitor

# Solutions:
# - Reduce input resolution in config
# - Increase detection confidence threshold
# - Use smaller YOLO model (yolov8n instead of yolov8s)
# - Skip frames if FPS too high
```

### GPU Not Detected

```bash
# Check NVIDIA driver
nvidia-smi

# Check container GPU access
docker run --rm --gpus all nvidia/cuda:11.8-base nvidia-smi

# Check nvidia-container-toolkit
dpkg -l | grep nvidia-container
```

### Database Connection Issues

```bash
# Test Supabase connection
curl https://your-project.supabase.co/rest/v1/ \
  -H "apikey: your-key" \
  -H "Authorization: Bearer your-key"

# Check offline queue
docker exec entrance-monitor cat /app/data/offline_events.json
```

---

## Backup & Recovery

### Backup Identity Database

```bash
# Copy from container
docker cp entrance-monitor:/app/data/identities.pkl ./backup/

# Or mount volume and backup
docker run --rm \
  -v entrance-data:/data \
  -v $(pwd)/backup:/backup \
  alpine cp /data/identities.pkl /backup/
```

### Restore Identity Database

```bash
# Copy to container
docker cp ./backup/identities.pkl entrance-monitor:/app/data/

# Restart to reload
docker restart entrance-monitor
```

---

## Support

For issues and feature requests, please open an issue in the repository.

