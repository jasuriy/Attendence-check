"""Event logging module for persisting crossing events to Supabase with offline fallback."""

import json
import time
import uuid
import threading
from queue import Queue, Empty
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from datetime import datetime
from dataclasses import dataclass, field

from src.core.logger import get_logger
from src.logic.line_crossing import CrossingEvent

logger = get_logger(__name__)


@dataclass
class LoggedEvent:
    """Structured event for database persistence and WebSocket broadcast."""
    event_id: str
    person_id: str
    track_id: int
    direction: str
    timestamp: str
    camera_id: str
    confidence: float
    face_detected: bool
    embedding_id: Optional[str] = None
    face_thumbnail_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for database insertion."""
        return {
            "id": self.event_id,
            "identity_name": self.person_id,
            "track_id": self.track_id,
            "direction": self.direction,
            "timestamp": self.timestamp,
            "camera_id": self.camera_id,
            "confidence": self.confidence,
            "face_detected": self.face_detected,
            "face_thumbnail_path": self.face_thumbnail_path
        }
    
    def to_websocket_payload(self) -> Dict[str, Any]:
        """Convert to WebSocket broadcast format."""
        return {
            "type": "crossing",
            "event_id": self.event_id,
            "camera_id": self.camera_id,
            "direction": self.direction.upper(),
            "identity": self.person_id,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "track_id": self.track_id,
            "face_detected": self.face_detected,
            "face_thumbnail": None,  # Thumbnail URL built on demand
            "face_thumbnail_url": f"/api/events/{self.event_id}/thumbnail" if self.face_detected else None
        }


class EventLogger:
    """
    Handles event persistence to Supabase with offline fallback.

    Features:
    - Async batched writes to avoid blocking main loop
    - Automatic retry on failure
    - Offline queue for network unavailability
    - Thread-safe event buffering
    - WebSocket event broadcasting callback
    """

    def __init__(
        self,
        supabase_url: str = "",
        supabase_key: str = "",
        batch_size: int = 10,
        flush_interval: float = 5.0,
        retry_attempts: int = 3,
        offline_queue_path: str = "data/offline_events.json",
        on_event_callback: Optional[Callable[[LoggedEvent], None]] = None
    ):
        """
        Initialize event logger.

        Args:
            supabase_url: Supabase project URL
            supabase_key: Supabase service key
            batch_size: Number of events to batch before writing
            flush_interval: Maximum seconds before forcing a write
            retry_attempts: Number of retries on write failure
            offline_queue_path: Path for offline event queue
            on_event_callback: Callback for each logged event (for WebSocket broadcast)
        """
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.retry_attempts = retry_attempts
        self.offline_queue_path = Path(offline_queue_path)
        self._on_event_callback = on_event_callback

        self._event_queue: Queue = Queue()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Statistics
        self._events_logged = 0
        self._events_failed = 0
        self._last_write_time = 0.0

        # Initialize Supabase client
        self._supabase = None
        self._init_supabase(supabase_url, supabase_key)

        # Load any offline events from previous runs
        self._offline_events: List[Dict] = []
        self._load_offline_queue()

    def _init_supabase(self, url: str, key: str) -> None:
        """Initialize Supabase client if credentials provided."""
        if not url or not key:
            logger.warning("Supabase credentials not provided, using offline mode only")
            return

        try:
            from supabase import create_client
            self._supabase = create_client(url, key)
            logger.info("Supabase client initialized for EventLogger")
        except ImportError:
            logger.warning(
                "supabase package not installed. "
                "Install with: pip install supabase"
            )
        except Exception as e:
            logger.error(f"Failed to initialize Supabase client: {e}")

    def _load_offline_queue(self) -> None:
        """Load offline events from disk."""
        if not self.offline_queue_path.exists():
            return

        try:
            with open(self.offline_queue_path, 'r') as f:
                self._offline_events = json.load(f)
            if self._offline_events:
                logger.info(f"Loaded {len(self._offline_events)} offline events from disk")
        except Exception as e:
            logger.warning(f"Failed to load offline queue: {e}")
            self._offline_events = []

    def _save_offline_queue(self) -> None:
        """Persist offline events to disk."""
        self.offline_queue_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(self.offline_queue_path, 'w') as f:
                json.dump(self._offline_events, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save offline queue: {e}")

    def set_event_callback(self, callback: Callable[[LoggedEvent], None]) -> None:
        """
        Set callback for event broadcasting (e.g., WebSocket).
        
        Args:
            callback: Function called with each LoggedEvent
        """
        self._on_event_callback = callback

    def log_event(
        self,
        crossing: CrossingEvent,
        identity: str,
        confidence: float,
        camera_id: str,
        face_detected: bool = True,
        face_thumbnail_path: Optional[str] = None
    ) -> LoggedEvent:
        """
        Queue a crossing event for logging.

        This method is non-blocking and thread-safe.

        Args:
            crossing: CrossingEvent from line detector
            identity: Recognized identity or "Unknown_<track_id>"
            confidence: Recognition confidence (0.0-1.0)
            camera_id: Camera identifier
            face_detected: Whether a face was detected
            face_thumbnail_path: Optional path to face thumbnail

        Returns:
            LoggedEvent that was queued
        """
        event = LoggedEvent(
            event_id=str(uuid.uuid4()),
            person_id=identity,
            track_id=crossing.track_id,
            direction=crossing.direction.value,
            timestamp=datetime.fromtimestamp(crossing.timestamp).isoformat(),
            camera_id=camera_id,
            confidence=confidence,
            face_detected=face_detected,
            face_thumbnail_path=face_thumbnail_path
        )

        # Queue for database persistence
        self._event_queue.put(event.to_dict())

        # Trigger callback for WebSocket broadcast
        if self._on_event_callback:
            try:
                self._on_event_callback(event)
            except Exception as e:
                logger.warning(f"Event callback failed: {e}")

        return event

    def start(self) -> None:
        """Start the background writer thread."""
        if self._running:
            logger.warning("EventLogger already running")
            return

        self._running = True
        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()
        logger.info("EventLogger background writer started")

    def stop(self) -> None:
        """Stop the logger and flush remaining events."""
        self._running = False

        # Flush any remaining events
        self.flush()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

        # Save offline queue
        if self._offline_events:
            self._save_offline_queue()

        logger.info(
            f"EventLogger stopped. "
            f"Total logged: {self._events_logged}, Failed: {self._events_failed}"
        )

    def flush(self) -> None:
        """Force write all buffered events."""
        events = []
        while not self._event_queue.empty():
            try:
                events.append(self._event_queue.get_nowait())
            except Empty:
                break

        if events:
            self._write_events(events)

    def _writer_loop(self) -> None:
        """Background loop for batched event writing."""
        buffer: List[Dict] = []
        last_flush = time.time()

        while self._running or not self._event_queue.empty():
            # Try to get events from queue
            try:
                event = self._event_queue.get(timeout=0.5)
                buffer.append(event)
            except Empty:
                pass

            # Check if we should flush
            should_flush = (
                len(buffer) >= self.batch_size or
                (buffer and time.time() - last_flush >= self.flush_interval)
            )

            if should_flush:
                self._write_events(buffer)
                buffer = []
                last_flush = time.time()

            # Periodically try to flush offline events
            if self._supabase and self._offline_events and time.time() - self._last_write_time > 30:
                self._retry_offline_events()

    def _write_events(self, events: List[Dict]) -> bool:
        """
        Write events to Supabase or offline queue.

        Args:
            events: List of event dictionaries

        Returns:
            True if write succeeded, False otherwise
        """
        if not events:
            return True

        self._last_write_time = time.time()

        if self._supabase:
            for attempt in range(self.retry_attempts):
                try:
                    response = self._supabase.table("crossing_events").insert(events).execute()
                    
                    with self._lock:
                        self._events_logged += len(events)
                    
                    logger.debug(f"Wrote {len(events)} events to Supabase")
                    return True

                except Exception as e:
                    logger.warning(
                        f"Supabase write failed (attempt {attempt + 1}/{self.retry_attempts}): {e}"
                    )
                    if attempt < self.retry_attempts - 1:
                        time.sleep(1.0 * (attempt + 1))  # Exponential backoff

        # Fallback to offline queue
        with self._lock:
            self._offline_events.extend(events)
            self._events_failed += len(events)

        self._save_offline_queue()
        logger.debug(f"Saved {len(events)} events to offline queue")
        return False

    def _retry_offline_events(self) -> None:
        """Attempt to write offline events to Supabase."""
        if not self._offline_events or not self._supabase:
            return

        with self._lock:
            events_to_retry = self._offline_events.copy()

        try:
            # Try batch insert
            batch_size = 50
            success_count = 0

            for i in range(0, len(events_to_retry), batch_size):
                batch = events_to_retry[i:i + batch_size]
                try:
                    self._supabase.table("crossing_events").insert(batch).execute()
                    success_count += len(batch)
                except Exception as e:
                    logger.warning(f"Failed to sync offline batch: {e}")
                    break

            if success_count > 0:
                with self._lock:
                    self._offline_events = self._offline_events[success_count:]
                    self._events_logged += success_count
                    self._events_failed -= success_count

                self._save_offline_queue()
                logger.info(f"Synced {success_count} offline events to Supabase")

        except Exception as e:
            logger.warning(f"Failed to retry offline events: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Get logger statistics."""
        return {
            "events_logged": self._events_logged,
            "events_failed": self._events_failed,
            "offline_queue_size": len(self._offline_events),
            "pending_queue_size": self._event_queue.qsize(),
            "supabase_connected": self._supabase is not None
        }

    @property
    def is_connected(self) -> bool:
        """Check if Supabase is connected."""
        return self._supabase is not None

    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
        return False
