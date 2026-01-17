"""Frame acquisition module for video stream handling."""

import time
import threading
from queue import Queue, Empty
from typing import Tuple, Optional

import cv2
import numpy as np

from src.core.exceptions import VideoSourceError
from src.core.logger import get_logger

logger = get_logger(__name__)


class FrameAcquisition:
    """
    Handles video stream input with threaded buffering.

    Supports RTSP streams, video files, and USB cameras.
    Uses a separate thread to continuously read frames,
    preventing frame drops due to processing delays.
    """

    def __init__(
        self,
        source: str,
        buffer_size: int = 3,
        width: Optional[int] = None,
        height: Optional[int] = None
    ):
        """
        Initialize frame acquisition.

        Args:
            source: Video source (camera index, RTSP URL, or file path)
            buffer_size: Maximum frames to buffer
            width: Optional frame width to resize to
            height: Optional frame height to resize to
        """
        self.source = source
        self.buffer_size = buffer_size
        self.target_width = width
        self.target_height = height

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_queue: Queue = Queue(maxsize=buffer_size)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Stream properties
        self.fps: float = 30.0
        self.width: int = 0
        self.height: int = 0
        self.frame_count: int = 0

    def _parse_source(self) -> any:
        """Parse source string to appropriate type."""
        # Check if it's a camera index
        if self.source.isdigit():
            return int(self.source)
        return self.source

    def _connect(self) -> bool:
        """Establish connection to video source."""
        source = self._parse_source()

        try:
            self._cap = cv2.VideoCapture(source)

            if not self._cap.isOpened():
                raise VideoSourceError(f"Cannot open video source: {self.source}")

            # Get stream properties
            self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Set buffer size for RTSP streams
            if isinstance(source, str) and source.startswith("rtsp"):
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            logger.info(
                f"Connected to video source: {self.source} "
                f"({self.width}x{self.height} @ {self.fps:.1f} FPS)"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to connect to video source: {e}")
            return False

    def _acquisition_loop(self) -> None:
        """Main acquisition loop running in separate thread."""
        reconnect_delay = 1.0
        max_reconnect_delay = 30.0

        while self._running:
            if self._cap is None or not self._cap.isOpened():
                logger.warning(f"Attempting to reconnect in {reconnect_delay}s...")
                time.sleep(reconnect_delay)

                if self._connect():
                    reconnect_delay = 1.0
                else:
                    reconnect_delay = min(reconnect_delay * 2, max_reconnect_delay)
                continue

            ret, frame = self._cap.read()
            timestamp = time.time()

            if not ret:
                logger.warning("Failed to read frame")
                with self._lock:
                    if self._cap:
                        self._cap.release()
                        self._cap = None
                continue

            # Resize if needed
            if self.target_width and self.target_height:
                if frame.shape[1] != self.target_width or frame.shape[0] != self.target_height:
                    frame = cv2.resize(frame, (self.target_width, self.target_height))

            # Drop oldest frame if queue is full
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except Empty:
                    pass

            self._frame_queue.put((frame, timestamp))
            self.frame_count += 1

    def start(self) -> bool:
        """
        Start frame acquisition thread.

        Returns:
            True if started successfully, False otherwise
        """
        if self._running:
            logger.warning("Frame acquisition already running")
            return True

        if not self._connect():
            return False

        self._running = True
        self._thread = threading.Thread(target=self._acquisition_loop, daemon=True)
        self._thread.start()

        logger.info("Frame acquisition started")
        return True

    def read(self, timeout: float = 1.0) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        Read a frame from the buffer.

        Args:
            timeout: Maximum time to wait for a frame

        Returns:
            Tuple of (success, frame, timestamp)
        """
        try:
            frame, timestamp = self._frame_queue.get(timeout=timeout)
            return True, frame, timestamp
        except Empty:
            return False, None, 0.0

    def read_latest(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        Read the most recent frame, discarding older ones.

        Returns:
            Tuple of (success, frame, timestamp)
        """
        frame = None
        timestamp = 0.0

        # Drain queue to get latest frame
        while True:
            try:
                frame, timestamp = self._frame_queue.get_nowait()
            except Empty:
                break

        if frame is not None:
            return True, frame, timestamp
        return False, None, 0.0

    def stop(self) -> None:
        """Stop frame acquisition and cleanup resources."""
        self._running = False

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        with self._lock:
            if self._cap:
                self._cap.release()
                self._cap = None

        # Clear queue
        while not self._frame_queue.empty():
            try:
                self._frame_queue.get_nowait()
            except Empty:
                break

        logger.info("Frame acquisition stopped")

    def is_running(self) -> bool:
        """Check if acquisition is running."""
        return self._running and self._thread is not None and self._thread.is_alive()

    def get_properties(self) -> dict:
        """Get video source properties."""
        return {
            "source": self.source,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frame_count": self.frame_count
        }

    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
        return False
