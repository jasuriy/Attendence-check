"""FastAPI application for the Entrance Monitoring System."""

import asyncio
import base64
import time
from datetime import datetime, date
from typing import Any, Dict, List, Optional, Set

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from src.core.config import Config
from src.core.logger import get_logger
from src.database.event_logger import LoggedEvent

logger = get_logger(__name__)


# =============================================================================
# RESPONSE MODELS
# =============================================================================

class StatsResponse(BaseModel):
    """Response model for system statistics."""
    cameras: Dict[str, dict]
    total_in: int
    total_out: int
    total_frames: int
    uptime_seconds: float


class EventResponse(BaseModel):
    """Response model for crossing event."""
    event_id: str
    track_id: int
    direction: str
    timestamp: str
    identity: Optional[str]
    confidence: float
    camera_id: str
    face_detected: bool
    face_thumbnail_url: Optional[str]


class EventListResponse(BaseModel):
    """Paginated event list response."""
    events: List[EventResponse]
    total: int
    page: int
    page_size: int
    has_more: bool


class IdentityCreate(BaseModel):
    """Request model for creating identity."""
    name: str
    metadata: Optional[Dict] = None


class IdentityResponse(BaseModel):
    """Response model for identity."""
    name: str
    metadata: Dict
    created_at: Optional[str]


class DailyStatsResponse(BaseModel):
    """Daily statistics response."""
    date: str
    camera_id: str
    total_in: int
    total_out: int
    unique_identities: int
    unknown_count: int


class HourlyStatsResponse(BaseModel):
    """Hourly breakdown response."""
    hour: int
    count_in: int
    count_out: int


class SummaryResponse(BaseModel):
    """Summary statistics response."""
    total_events: int
    total_in: int
    total_out: int
    unique_known_identities: int
    unknown_count: int
    camera_breakdown: Dict[str, Dict[str, int]]
    from_date: Optional[str]
    to_date: Optional[str]


# =============================================================================
# WEBSOCKET MANAGER
# =============================================================================

class WebSocketManager:
    """Manages WebSocket connections for live streaming and events."""

    def __init__(self):
        # Connections for video streams: {camera_id: set of websockets}
        self.stream_connections: Dict[str, Set[WebSocket]] = {}
        # Connections for events (all cameras)
        self.event_connections: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect_stream(self, websocket: WebSocket, camera_id: str) -> None:
        """Connect client to video stream for specific camera."""
        await websocket.accept()
        async with self._lock:
            if camera_id not in self.stream_connections:
                self.stream_connections[camera_id] = set()
            self.stream_connections[camera_id].add(websocket)
        logger.info(f"WebSocket stream connected: {camera_id}")

    async def disconnect_stream(self, websocket: WebSocket, camera_id: str) -> None:
        """Disconnect client from video stream."""
        async with self._lock:
            if camera_id in self.stream_connections:
                self.stream_connections[camera_id].discard(websocket)
                if not self.stream_connections[camera_id]:
                    del self.stream_connections[camera_id]
        logger.debug(f"WebSocket stream disconnected: {camera_id}")

    async def connect_events(self, websocket: WebSocket) -> None:
        """Connect client to events stream."""
        await websocket.accept()
        async with self._lock:
            self.event_connections.add(websocket)
        logger.info("WebSocket events connected")

    async def disconnect_events(self, websocket: WebSocket) -> None:
        """Disconnect client from events stream."""
        async with self._lock:
            self.event_connections.discard(websocket)
        logger.debug("WebSocket events disconnected")

    async def broadcast_frame(self, camera_id: str, frame: np.ndarray) -> None:
        """Broadcast a video frame to all connected clients for a camera."""
        if camera_id not in self.stream_connections:
            return

        # Encode frame as JPEG
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_base64 = base64.b64encode(buffer).decode('utf-8')

        message = {
            "type": "frame",
            "camera_id": camera_id,
            "data": frame_base64,
            "timestamp": time.time()
        }

        disconnected = []
        async with self._lock:
            connections = list(self.stream_connections.get(camera_id, []))

        for websocket in connections:
            try:
                await websocket.send_json(message)
            except Exception:
                disconnected.append(websocket)

        for ws in disconnected:
            await self.disconnect_stream(ws, camera_id)

    async def broadcast_event(self, event: LoggedEvent) -> None:
        """Broadcast a crossing event to all connected event clients."""
        if not self.event_connections:
            return

        message = event.to_websocket_payload()

        disconnected = []
        async with self._lock:
            connections = list(self.event_connections)

        for websocket in connections:
            try:
                await websocket.send_json(message)
            except Exception:
                disconnected.append(websocket)

        for ws in disconnected:
            await self.disconnect_events(ws)

    def get_stream_count(self, camera_id: Optional[str] = None) -> int:
        """Get number of active stream connections."""
        if camera_id:
            return len(self.stream_connections.get(camera_id, set()))
        return sum(len(conns) for conns in self.stream_connections.values())

    def get_event_count(self) -> int:
        """Get number of active event connections."""
        return len(self.event_connections)


# =============================================================================
# APPLICATION FACTORY
# =============================================================================

def create_app(config: Config, monitor=None) -> FastAPI:
    """
    Create and configure the FastAPI application.

    Args:
        config: Application configuration
        monitor: Optional EntranceMonitor instance for live data

    Returns:
        Configured FastAPI application
    """
    app = FastAPI(
        title="Face Attendance Check API",
        description="API for real-time face attendance tracking with recognition",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # WebSocket manager
    ws_manager = WebSocketManager()
    app.state.ws_manager = ws_manager
    app.state.monitor = monitor
    app.state.config = config
    app.state.start_time = time.time()

    # Register event callback for WebSocket broadcasting
    if monitor:
        def on_event(event: LoggedEvent):
            # Schedule async broadcast from sync context
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.create_task(ws_manager.broadcast_event(event))
            except RuntimeError:
                pass  # No event loop available

        monitor.add_event_callback(on_event)

    # =========================================================================
    # HEALTH & STATUS ENDPOINTS
    # =========================================================================

    @app.get("/health")
    async def health_check():
        """Health check endpoint for Docker/Kubernetes."""
        return {
            "status": "healthy",
            "uptime": time.time() - app.state.start_time,
            "timestamp": datetime.now().isoformat()
        }

    @app.get("/stats", response_model=StatsResponse)
    async def get_stats():
        """Get current system statistics."""
        if app.state.monitor is None:
            raise HTTPException(status_code=503, detail="Monitor not running")

        all_stats = app.state.monitor.get_all_stats()
        total_in = sum(s.get("count_in", 0) for s in all_stats.values())
        total_out = sum(s.get("count_out", 0) for s in all_stats.values())
        total_frames = sum(s.get("frame_count", 0) for s in all_stats.values())

        return StatsResponse(
            cameras=all_stats,
            total_in=total_in,
            total_out=total_out,
            total_frames=total_frames,
            uptime_seconds=time.time() - app.state.start_time
        )

    @app.get("/cameras")
    async def list_cameras():
        """List configured cameras."""
        cameras = []
        for cam_type, cam_config in config.cameras.items():
            cameras.append({
                "id": cam_config.id,
                "name": cam_config.name,
                "type": cam_type,
                "enabled": cam_config.enabled,
                "resolution": f"{cam_config.width}x{cam_config.height}",
                "source": cam_config.source
            })
        return {"cameras": cameras}

    # =========================================================================
    # EVENTS ENDPOINTS (with pagination and filtering)
    # =========================================================================

    @app.get("/events", response_model=EventListResponse)
    async def get_events(
        camera_id: Optional[str] = Query(None, description="Filter by camera ID"),
        direction: Optional[str] = Query(None, description="Filter by direction (in/out)"),
        identity: Optional[str] = Query(None, description="Filter by identity name"),
        from_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
        to_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
        page: int = Query(1, ge=1, description="Page number"),
        page_size: int = Query(25, ge=1, le=100, description="Items per page")
    ):
        """Get crossing events with filtering and pagination."""
        # Parse dates
        from_dt = None
        to_dt = None
        if from_date:
            try:
                from_dt = datetime.fromisoformat(from_date)
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid from_date format")
        if to_date:
            try:
                to_dt = datetime.fromisoformat(to_date)
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid to_date format")

        # Get Supabase client from monitor
        supabase = None
        if app.state.monitor:
            supabase = app.state.monitor.get_supabase_client()

        events = []
        total = 0

        if supabase and supabase.is_connected:
            # Query from Supabase
            offset = (page - 1) * page_size
            event_records, total = supabase.get_events(
                camera_id=camera_id,
                direction=direction,
                identity=identity,
                from_date=from_dt,
                to_date=to_dt,
                limit=page_size,
                offset=offset
            )

            for rec in event_records:
                events.append(EventResponse(
                    event_id=rec.id,
                    track_id=rec.track_id,
                    direction=rec.direction.upper(),
                    timestamp=rec.timestamp,
                    identity=rec.identity_name,
                    confidence=rec.confidence,
                    camera_id=rec.camera_id,
                    face_detected=rec.face_detected,
                    face_thumbnail_url=f"/api/events/{rec.id}/thumbnail" if rec.face_detected else None
                ))
        else:
            # Fallback to in-memory events from line detectors
            if app.state.monitor:
                for cam_type, pipeline in app.state.monitor._pipelines.items():
                    if camera_id and pipeline.camera_config.id != camera_id:
                        continue
                    if pipeline._line_detector:
                        cam_events = pipeline._line_detector.get_events(limit=page_size)
                        for evt in cam_events:
                            if direction and evt.direction.value != direction:
                                continue
                            events.append(EventResponse(
                                event_id=str(hash(f"{evt.track_id}_{evt.timestamp}")),
                                track_id=evt.track_id,
                                direction=evt.direction.value.upper(),
                                timestamp=datetime.fromtimestamp(evt.timestamp).isoformat(),
                                identity=None,
                                confidence=evt.confidence,
                                camera_id=pipeline.camera_config.id,
                                face_detected=False,
                                face_thumbnail_url=None
                            ))
                total = len(events)
                # Apply pagination
                start = (page - 1) * page_size
                events = events[start:start + page_size]

        return EventListResponse(
            events=events,
            total=total,
            page=page,
            page_size=page_size,
            has_more=(page * page_size) < total
        )

    @app.get("/events/{event_id}")
    async def get_event(event_id: str):
        """Get a specific event by ID."""
        supabase = None
        if app.state.monitor:
            supabase = app.state.monitor.get_supabase_client()

        if supabase and supabase.is_connected:
            event = supabase.get_event_by_id(event_id)
            if event:
                return event
        
        raise HTTPException(status_code=404, detail="Event not found")

    @app.get("/events/{event_id}/thumbnail")
    async def get_event_thumbnail(event_id: str):
        """Get face thumbnail for an event."""
        # TODO: Implement thumbnail storage and retrieval
        raise HTTPException(status_code=501, detail="Thumbnail storage not implemented")

    # =========================================================================
    # REPORTS ENDPOINTS
    # =========================================================================

    @app.get("/reports/summary", response_model=SummaryResponse)
    async def get_summary(
        camera_id: Optional[str] = Query(None),
        from_date: Optional[str] = Query(None),
        to_date: Optional[str] = Query(None)
    ):
        """Get summary statistics for a date range."""
        supabase = None
        if app.state.monitor:
            supabase = app.state.monitor.get_supabase_client()

        if not supabase or not supabase.is_connected:
            raise HTTPException(status_code=503, detail="Database not available")

        # Parse dates
        from_d = date.fromisoformat(from_date) if from_date else None
        to_d = date.fromisoformat(to_date) if to_date else None

        summary = supabase.get_summary(
            camera_id=camera_id,
            from_date=from_d,
            to_date=to_d
        )

        return SummaryResponse(**summary)

    @app.get("/reports/daily", response_model=List[DailyStatsResponse])
    async def get_daily_stats(
        camera_id: Optional[str] = Query(None),
        from_date: Optional[str] = Query(None),
        to_date: Optional[str] = Query(None)
    ):
        """Get daily statistics."""
        supabase = None
        if app.state.monitor:
            supabase = app.state.monitor.get_supabase_client()

        if not supabase or not supabase.is_connected:
            raise HTTPException(status_code=503, detail="Database not available")

        from_d = date.fromisoformat(from_date) if from_date else None
        to_d = date.fromisoformat(to_date) if to_date else None

        stats = supabase.get_daily_statistics(
            camera_id=camera_id,
            from_date=from_d,
            to_date=to_d
        )

        return [
            DailyStatsResponse(
                date=s.date,
                camera_id=s.camera_id,
                total_in=s.total_in,
                total_out=s.total_out,
                unique_identities=s.unique_identities,
                unknown_count=s.unknown_count
            )
            for s in stats
        ]

    @app.get("/reports/hourly", response_model=List[HourlyStatsResponse])
    async def get_hourly_stats(
        camera_id: Optional[str] = Query(None),
        target_date: Optional[str] = Query(None, description="Date (YYYY-MM-DD), defaults to today")
    ):
        """Get hourly breakdown for a specific date."""
        supabase = None
        if app.state.monitor:
            supabase = app.state.monitor.get_supabase_client()

        if not supabase or not supabase.is_connected:
            raise HTTPException(status_code=503, detail="Database not available")

        target_d = date.fromisoformat(target_date) if target_date else None

        hourly = supabase.get_hourly_aggregation(
            camera_id=camera_id,
            target_date=target_d
        )

        return [
            HourlyStatsResponse(
                hour=hour,
                count_in=data["in"],
                count_out=data["out"]
            )
            for hour, data in sorted(hourly.items())
        ]

    # =========================================================================
    # IDENTITY ENDPOINTS
    # =========================================================================

    @app.get("/identities", response_model=List[IdentityResponse])
    async def list_identities():
        """List all registered identities."""
        if app.state.monitor is None:
            raise HTTPException(status_code=503, detail="Monitor not running")

        face_recognizer = app.state.monitor.get_face_recognizer()
        if not face_recognizer:
            raise HTTPException(status_code=503, detail="Face recognition not enabled")

        db = face_recognizer.get_identity_db()
        identities = []
        
        for name in db.list_identities():
            info = db.get_identity(name)
            identities.append(IdentityResponse(
                name=name,
                metadata=info.get("metadata", {}),
                created_at=info.get("created_at")
            ))

        return identities

    @app.post("/identities", response_model=IdentityResponse)
    async def create_identity(
        name: str,
        file: UploadFile = File(...),
        metadata: Optional[str] = None
    ):
        """Create a new identity from face image."""
        if app.state.monitor is None:
            raise HTTPException(status_code=503, detail="Monitor not running")

        face_recognizer = app.state.monitor.get_face_recognizer()
        if not face_recognizer:
            raise HTTPException(status_code=503, detail="Face recognition not enabled")

        # Read and decode image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        # Detect face and get embedding
        detection = face_recognizer.detect_face(image)

        if detection is None:
            raise HTTPException(status_code=400, detail="No face detected in image")

        if detection.embedding is None:
            raise HTTPException(status_code=400, detail="Could not extract face embedding")

        # Parse metadata
        meta_dict = {}
        if metadata:
            import json
            try:
                meta_dict = json.loads(metadata)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid metadata JSON")

        # Add to local database
        success = face_recognizer.add_identity(name, detection.embedding, meta_dict)

        if not success:
            raise HTTPException(status_code=500, detail="Failed to add identity")

        # Sync to cloud if available
        supabase = app.state.monitor.get_supabase_client()
        if supabase and supabase.is_connected:
            supabase.add_identity(name, detection.embedding, meta_dict)

        return IdentityResponse(
            name=name,
            metadata=meta_dict,
            created_at=datetime.now().isoformat()
        )

    @app.delete("/identities/{name}")
    async def delete_identity(name: str):
        """Delete an identity."""
        if app.state.monitor is None:
            raise HTTPException(status_code=503, detail="Monitor not running")

        face_recognizer = app.state.monitor.get_face_recognizer()
        if not face_recognizer:
            raise HTTPException(status_code=503, detail="Face recognition not enabled")

        db = face_recognizer.get_identity_db()
        if db.remove_identity(name):
            # Also remove from cloud
            supabase = app.state.monitor.get_supabase_client()
            if supabase and supabase.is_connected:
                supabase.delete_identity(name)
            
            return {"status": "deleted", "name": name}
        else:
            raise HTTPException(status_code=404, detail="Identity not found")

    # =========================================================================
    # WEBSOCKET ENDPOINTS
    # =========================================================================

    @app.websocket("/ws/stream/{camera_id}")
    async def websocket_stream(websocket: WebSocket, camera_id: str):
        """WebSocket endpoint for live camera stream."""
        await ws_manager.connect_stream(websocket, camera_id)

        try:
            # Find the pipeline for this camera
            pipeline = None
            if app.state.monitor:
                for cam_type, p in app.state.monitor._pipelines.items():
                    if p.camera_config.id == camera_id or cam_type == camera_id:
                        pipeline = p
                        break

            if pipeline is None:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Camera {camera_id} not found"
                })
                await websocket.close()
                return

            # Stream frames
            while True:
                frame = pipeline.get_current_frame()
                if frame is not None:
                    # Encode and send
                    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    frame_base64 = base64.b64encode(buffer).decode('utf-8')
                    
                    await websocket.send_json({
                        "type": "frame",
                        "camera_id": camera_id,
                        "data": frame_base64,
                        "timestamp": time.time()
                    })

                # Rate limit to ~30 FPS
                await asyncio.sleep(0.033)

        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.warning(f"WebSocket stream error: {e}")
        finally:
            await ws_manager.disconnect_stream(websocket, camera_id)

    @app.websocket("/ws/events")
    async def websocket_events(websocket: WebSocket):
        """WebSocket endpoint for real-time crossing events."""
        await ws_manager.connect_events(websocket)

        try:
            # Send initial connection confirmation
            await websocket.send_json({
                "type": "connected",
                "message": "Connected to events stream",
                "timestamp": time.time()
            })

            # Keep connection alive and wait for events
            while True:
                try:
                    # Wait for any client message (ping/pong)
                    message = await asyncio.wait_for(
                        websocket.receive_text(),
                        timeout=30.0
                    )
                    
                    # Respond to ping
                    if message == "ping":
                        await websocket.send_json({"type": "pong"})
                        
                except asyncio.TimeoutError:
                    # Send keep-alive ping
                    await websocket.send_json({
                        "type": "ping",
                        "timestamp": time.time()
                    })

        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.warning(f"WebSocket events error: {e}")
        finally:
            await ws_manager.disconnect_events(websocket)

    return app
