"""Main entry point for the Entrance Monitoring System."""

import sys
import time
import signal
import argparse
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.core.config import load_config, Config, CameraConfig
from src.core.logger import setup_logger, get_logger
from src.core.exceptions import EntranceMonitorError
from src.video.frame_acquisition import FrameAcquisition
from src.video.visualization import Visualizer
from src.detection.person_detector import PersonDetector
from src.tracking.byte_tracker import ByteTracker, Track
from src.logic.line_crossing import LineCrossingDetector, CrossingEvent, Direction
from src.recognition.face_recognizer import FaceRecognizer, RecognitionResult
from src.database.event_logger import EventLogger, LoggedEvent
from src.database.supabase_client import SupabaseClient
from src.database.identity_sync import IdentitySync


@dataclass
class CameraStats:
    """Statistics for a single camera."""
    frame_count: int = 0
    fps: float = 0.0
    count_in: int = 0
    count_out: int = 0
    last_fps_time: float = field(default_factory=time.time)


class CameraPipeline:
    """
    Processing pipeline for a single camera.

    Handles frame acquisition, detection, tracking, and line crossing
    for one camera stream.
    """

    def __init__(
        self,
        camera_config: CameraConfig,
        detector: PersonDetector,
        config: Config,
        event_logger: Optional[EventLogger] = None,
        face_recognizer: Optional[FaceRecognizer] = None
    ):
        """
        Initialize camera pipeline.

        Args:
            camera_config: Configuration for this camera
            detector: Shared person detector instance
            config: Global configuration
            event_logger: Shared event logger instance
            face_recognizer: Shared face recognizer instance
        """
        self.camera_config = camera_config
        self.detector = detector
        self.config = config
        self.logger = get_logger(f"pipeline.{camera_config.id}")

        self.stats = CameraStats()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Components - frame acquisition and tracker are per-camera
        self._frame_acquisition: Optional[FrameAcquisition] = None
        self._tracker: Optional[ByteTracker] = None
        self._line_detector: Optional[LineCrossingDetector] = None
        self._visualizer: Optional[Visualizer] = None
        
        # Shared components from EntranceMonitor
        self._face_recognizer = face_recognizer
        self._event_logger = event_logger

        # Current frame for external access (e.g., WebSocket streaming)
        self._current_frame: Optional[np.ndarray] = None
        self._current_detections = []
        self._current_tracks = []

    def _initialize(self) -> bool:
        """Initialize pipeline components."""
        self.logger.info(f"Initializing pipeline for camera: {self.camera_config.name}")

        # Frame acquisition
        self._frame_acquisition = FrameAcquisition(
            source=self.camera_config.source,
            buffer_size=self.camera_config.buffer_size,
            width=self.camera_config.width,
            height=self.camera_config.height
        )

        # ByteTrack tracker (per camera - tracks are camera-specific)
        self._tracker = ByteTracker(
            max_age=self.config.tracking.max_age,
            min_hits=self.config.tracking.min_hits,
            iou_threshold=self.config.tracking.iou_threshold,
            high_threshold=self.config.tracking.high_threshold,
            low_threshold=self.config.tracking.low_threshold
        )

        # Line crossing detector (per camera - different lines)
        self._line_detector = LineCrossingDetector(
            line_start=self.camera_config.line.start,
            line_end=self.camera_config.line.end,
            in_direction=self.camera_config.line.direction,
            cooldown_frames=self.config.line_crossing.cooldown_frames,
            min_trajectory_points=self.config.line_crossing.min_trajectory_length
        )

        # Visualizer
        self._visualizer = Visualizer(
            show_tracks=self.config.visualization.show_tracks,
            show_line=self.config.visualization.show_line,
            show_fps=self.config.visualization.show_fps,
            line_start=self.camera_config.line.start,
            line_end=self.camera_config.line.end
        )

        # Start frame acquisition
        if not self._frame_acquisition.start():
            self.logger.error("Failed to start frame acquisition")
            return False

        self.logger.info(f"Pipeline initialized for {self.camera_config.id}")
        return True

    def _update_fps(self) -> None:
        """Update FPS calculation."""
        self.stats.frame_count += 1
        fps_interval = 10

        if self.stats.frame_count % fps_interval == 0:
            current_time = time.time()
            elapsed = current_time - self.stats.last_fps_time
            self.stats.fps = fps_interval / elapsed if elapsed > 0 else 0
            self.stats.last_fps_time = current_time

    def _process_crossing_event(
        self,
        event: CrossingEvent,
        frame: np.ndarray
    ) -> str:
        """
        Process a crossing event with face recognition and logging.
        
        Args:
            event: The crossing event
            frame: Current frame for face capture
            
        Returns:
            Identity string
        """
        identity = f"Unknown_{event.track_id}"
        confidence = 0.0
        face_detected = False
        
        # Attempt face recognition
        if self._face_recognizer is not None:
            result = self._face_recognizer.recognize_track(event.track_id)
            face_detected = result.face_detected
            if result.identity:
                identity = result.identity
                confidence = result.confidence
            elif result.face_detected:
                identity = f"{self.config.face_recognition.unknown_prefix}_{event.track_id}"
        
        self.logger.info(
            f"[{self.camera_config.id}] Crossing: {event.direction.value} - "
            f"{identity} (conf={confidence:.2f}, face={face_detected})"
        )
        
        # Log event to database
        if self._event_logger is not None:
            self._event_logger.log_event(
                crossing=event,
                identity=identity,
                confidence=confidence,
                camera_id=self.camera_config.id,
                face_detected=face_detected
            )
        
        return identity

    def _process_frame(self, frame: np.ndarray, timestamp: float) -> np.ndarray:
        """
        Process a single frame through the pipeline.

        Args:
            frame: Input frame
            timestamp: Frame timestamp

        Returns:
            Annotated frame
        """
        # Phase 1: Person detection
        detections = self.detector.detect(frame)

        with self._lock:
            self._current_detections = detections

        # Phase 2: Tracking
        tracks = []
        if self._tracker is not None:
            # Convert detections to tracker format
            if detections:
                det_array = np.array([[*d.bbox, d.confidence] for d in detections])
            else:
                det_array = np.empty((0, 5))
            tracks = self._tracker.update(det_array)

        with self._lock:
            self._current_tracks = tracks

        # Phase 4: Capture faces for all tracks (continuous buffering)
        if self._face_recognizer is not None:
            for track in tracks:
                self._face_recognizer.capture_face(
                    track_id=track.track_id,
                    frame=frame,
                    person_bbox=track.bbox.tolist()
                )

        # Phase 3: Line crossing detection with identity recognition
        if self._line_detector is not None:
            crossing_events = self._line_detector.check_crossings(tracks)
            for event in crossing_events:
                identity = self._process_crossing_event(event, frame)

                # Add visual notification with identity
                if self._visualizer:
                    self._visualizer.add_event(
                        f"{event.direction.value}: {identity}",
                        duration=60
                    )

            # Get counts from detector
            self.stats.count_in, self.stats.count_out = self._line_detector.get_counts()

            # Cleanup stale track data
            active_ids = {t.track_id for t in tracks}
            self._line_detector.cleanup_stale_tracks(active_ids)
            if self._face_recognizer is not None:
                self._face_recognizer.cleanup_stale_tracks(active_ids)

        # Update FPS
        self._update_fps()

        # Visualization
        if self.config.visualization.enabled:
            annotated = self._visualizer.draw(
                frame,
                detections=detections,
                tracks=tracks if tracks else None,
                fps=self.stats.fps
            )
            self._visualizer.update_counts(self.stats.count_in, self.stats.count_out)
            return annotated

        return frame

    def _run_loop(self) -> None:
        """Main processing loop for this camera."""
        self.logger.info(f"Starting processing loop for {self.camera_config.id}")

        while self._running:
            success, frame, timestamp = self._frame_acquisition.read(timeout=1.0)

            if not success:
                if not self._frame_acquisition.is_running():
                    self.logger.warning("Frame acquisition stopped")
                    break
                continue

            # Process frame
            annotated = self._process_frame(frame, timestamp)

            with self._lock:
                self._current_frame = annotated.copy()

        self.logger.info(f"Processing loop stopped for {self.camera_config.id}")

    def start(self) -> bool:
        """Start the camera pipeline in a background thread."""
        if self._running:
            return True

        if not self._initialize():
            return False

        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        """Stop the camera pipeline."""
        self._running = False

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

        if self._frame_acquisition:
            self._frame_acquisition.stop()

        self.logger.info(
            f"Pipeline stopped for {self.camera_config.id}. "
            f"Frames: {self.stats.frame_count}, FPS: {self.stats.fps:.1f}"
        )

    def get_current_frame(self) -> Optional[np.ndarray]:
        """Get the current annotated frame (thread-safe)."""
        with self._lock:
            return self._current_frame.copy() if self._current_frame is not None else None

    def get_stats(self) -> dict:
        """Get current statistics."""
        return {
            "camera_id": self.camera_config.id,
            "camera_name": self.camera_config.name,
            "camera_type": self.camera_config.camera_type,
            "frame_count": self.stats.frame_count,
            "fps": round(self.stats.fps, 1),
            "count_in": self.stats.count_in,
            "count_out": self.stats.count_out,
            "running": self._running
        }

    def is_running(self) -> bool:
        """Check if pipeline is running."""
        return self._running


class EntranceMonitor:
    """
    Main application class for entrance monitoring.

    Manages multiple camera pipelines and provides a unified interface
    for the system. Uses shared components (detector, face recognizer,
    event logger) across all cameras.
    """

    def __init__(self, config: Config):
        """
        Initialize entrance monitor.

        Args:
            config: Application configuration
        """
        self.config = config
        self.logger = get_logger(__name__)

        self._running = False
        self._pipelines: Dict[str, CameraPipeline] = {}
        
        # Shared components
        self._detector: Optional[PersonDetector] = None
        self._face_recognizer: Optional[FaceRecognizer] = None
        self._event_logger: Optional[EventLogger] = None
        self._supabase_client: Optional[SupabaseClient] = None
        self._identity_sync: Optional[IdentitySync] = None
        
        # Event callback for WebSocket broadcasting
        self._event_callbacks: List[Callable[[LoggedEvent], None]] = []

    def add_event_callback(self, callback: Callable[[LoggedEvent], None]) -> None:
        """
        Add callback for crossing events (for WebSocket broadcast).
        
        Args:
            callback: Function called with each LoggedEvent
        """
        self._event_callbacks.append(callback)

    def _broadcast_event(self, event: LoggedEvent) -> None:
        """Broadcast event to all registered callbacks."""
        for callback in self._event_callbacks:
            try:
                callback(event)
            except Exception as e:
                self.logger.warning(f"Event callback error: {e}")

    def _initialize_supabase(self) -> None:
        """Initialize Supabase client if configured."""
        if not self.config.database.enabled:
            self.logger.info("Database disabled in config")
            return
        
        url = self.config.database.supabase_url
        key = self.config.database.supabase_key
        
        if not url or not key:
            self.logger.warning("Supabase credentials not configured")
            return
        
        self._supabase_client = SupabaseClient(url, key)
        
        if self._supabase_client.is_connected:
            self.logger.info("Supabase client connected")
            
            # Register cameras in database
            for cam_type, cam_config in self.config.cameras.items():
                if cam_config.enabled:
                    self._supabase_client.register_camera(
                        camera_id=cam_config.id,
                        name=cam_config.name,
                        camera_type=cam_config.camera_type,
                        source=cam_config.source,
                        resolution=f"{cam_config.width}x{cam_config.height}"
                    )

    def _initialize_face_recognition(self) -> None:
        """Initialize face recognition if enabled."""
        if not self.config.face_recognition.enabled:
            self.logger.info("Face recognition disabled in config")
            return
        
        self._face_recognizer = FaceRecognizer(
            model_name=self.config.face_detection.model,
            detection_threshold=self.config.face_detection.detection_threshold,
            similarity_threshold=self.config.face_recognition.similarity_threshold,
            identity_db_path=self.config.face_recognition.identity_db_path,
            capture_window=self.config.face_detection.capture_window,
            device=self.config.detection.device
        )
        self.logger.info("Face recognizer initialized")
        
        # Sync identities from cloud if Supabase connected
        if self._supabase_client and self._supabase_client.is_connected:
            self._identity_sync = IdentitySync(
                local_db=self._face_recognizer.get_identity_db(),
                supabase_client=self._supabase_client
            )
            added, updated, total = self._identity_sync.sync_from_cloud()
            self.logger.info(
                f"Identity sync: {added} added, {updated} updated from cloud"
            )

    def _initialize_event_logger(self) -> None:
        """Initialize shared event logger."""
        self._event_logger = EventLogger(
            supabase_url=self.config.database.supabase_url if self.config.database.enabled else "",
            supabase_key=self.config.database.supabase_key if self.config.database.enabled else "",
            batch_size=self.config.database.batch_size,
            flush_interval=self.config.database.flush_interval,
            retry_attempts=self.config.database.retry_attempts,
            offline_queue_path=self.config.database.offline_queue_path,
            on_event_callback=self._broadcast_event
        )
        self._event_logger.start()
        self.logger.info("Event logger started")

    def _initialize(self) -> None:
        """Initialize shared components and camera pipelines."""
        self.logger.info("Initializing Entrance Monitor...")

        # Initialize Supabase first (for identity sync)
        self._initialize_supabase()
        
        # Shared person detector (one model, multiple cameras)
        self._detector = PersonDetector(
            model_path=self.config.detection.model,
            confidence_threshold=self.config.detection.confidence_threshold,
            nms_threshold=self.config.detection.nms_threshold,
            device=self.config.detection.device,
            input_size=self.config.detection.input_size
        )
        self.logger.info("Person detector initialized")
        
        # Initialize face recognition (loads local DB, syncs from cloud)
        self._initialize_face_recognition()
        
        # Initialize shared event logger
        self._initialize_event_logger()

        # Initialize pipelines for each enabled camera
        enabled_cameras = self.config.get_enabled_cameras()

        if not enabled_cameras:
            raise EntranceMonitorError("No cameras enabled in configuration")

        for cam_type, cam_config in enabled_cameras.items():
            pipeline = CameraPipeline(
                camera_config=cam_config,
                detector=self._detector,
                config=self.config,
                event_logger=self._event_logger,
                face_recognizer=self._face_recognizer
            )
            self._pipelines[cam_type] = pipeline
            self.logger.info(f"Created pipeline for {cam_type} camera: {cam_config.name}")

        self.logger.info(f"Initialized {len(self._pipelines)} camera pipeline(s)")

    def _display_loop(self) -> None:
        """Display combined view of all cameras."""
        window_name = self.config.visualization.window_name

        while self._running:
            frames = []

            for cam_type, pipeline in self._pipelines.items():
                frame = pipeline.get_current_frame()
                if frame is not None:
                    # Add camera label
                    label = f"{cam_type.upper()}: {pipeline.camera_config.name}"
                    cv2.putText(
                        frame, label, (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
                    )
                    frames.append(frame)

            if frames:
                # Stack frames horizontally for side-by-side view
                if len(frames) == 1:
                    combined = frames[0]
                else:
                    # Resize to same height if needed
                    max_height = max(f.shape[0] for f in frames)
                    resized = []
                    for f in frames:
                        if f.shape[0] != max_height:
                            scale = max_height / f.shape[0]
                            new_width = int(f.shape[1] * scale)
                            f = cv2.resize(f, (new_width, max_height))
                        resized.append(f)
                    combined = np.hstack(resized)

                cv2.imshow(window_name, combined)

            key = cv2.waitKey(30) & 0xFF
            if key == ord('q') or key == 27:
                self.logger.info("Quit requested by user")
                self._running = False
                break
            elif key == ord('s'):
                screenshot_path = f"screenshot_{int(time.time())}.jpg"
                if frames:
                    cv2.imwrite(screenshot_path, combined)
                    self.logger.info(f"Screenshot saved: {screenshot_path}")

    def run(self) -> None:
        """Run the entrance monitoring system."""
        self._initialize()

        # Start all pipelines
        for cam_type, pipeline in self._pipelines.items():
            if not pipeline.start():
                raise EntranceMonitorError(f"Failed to start pipeline for {cam_type}")

        self._running = True
        self.logger.info("Entrance Monitor started")

        try:
            if self.config.visualization.enabled:
                self._display_loop()
            else:
                # Headless mode - just wait for stop signal
                while self._running:
                    time.sleep(0.1)

        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")

        finally:
            self.stop()

    def stop(self) -> None:
        """Stop all pipelines and cleanup."""
        self._running = False

        # Stop all pipelines
        for cam_type, pipeline in self._pipelines.items():
            pipeline.stop()

        # Stop event logger
        if self._event_logger:
            self._event_logger.stop()

        cv2.destroyAllWindows()

        # Print final statistics
        total_in = 0
        total_out = 0
        total_frames = 0

        for cam_type, pipeline in self._pipelines.items():
            stats = pipeline.get_stats()
            total_in += stats["count_in"]
            total_out += stats["count_out"]
            total_frames += stats["frame_count"]
            self.logger.info(
                f"Camera {stats['camera_name']}: "
                f"{stats['frame_count']} frames, "
                f"FPS: {stats['fps']}, "
                f"IN: {stats['count_in']}, OUT: {stats['count_out']}"
            )

        # Event logger stats
        if self._event_logger:
            logger_stats = self._event_logger.get_stats()
            self.logger.info(
                f"Events: {logger_stats['events_logged']} logged, "
                f"{logger_stats['offline_queue_size']} offline"
            )

        self.logger.info(
            f"Total: {total_frames} frames processed, "
            f"IN: {total_in}, OUT: {total_out}"
        )

    def get_pipeline(self, camera_type: str) -> Optional[CameraPipeline]:
        """Get pipeline by camera type."""
        return self._pipelines.get(camera_type)

    def get_all_stats(self) -> Dict[str, dict]:
        """Get statistics for all cameras."""
        return {cam_type: p.get_stats() for cam_type, p in self._pipelines.items()}
    
    def get_event_logger(self) -> Optional[EventLogger]:
        """Get the shared event logger."""
        return self._event_logger
    
    def get_supabase_client(self) -> Optional[SupabaseClient]:
        """Get the Supabase client."""
        return self._supabase_client
    
    def get_face_recognizer(self) -> Optional[FaceRecognizer]:
        """Get the shared face recognizer."""
        return self._face_recognizer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Face Attendance Check with Dual Camera Support"
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "-d", "--device",
        type=str,
        default=None,
        help="Device for inference (cuda:0 or cpu)"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable visualization window"
    )
    parser.add_argument(
        "--single-camera",
        type=str,
        choices=["entry", "exit"],
        default=None,
        help="Run only one camera (for testing)"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Load configuration
    config = load_config(args.config)

    # Setup logging
    setup_logger(
        log_level=config.logging.level,
        log_file=config.logging.file,
        rotation=config.logging.rotation,
        retention=config.logging.retention
    )

    logger = get_logger(__name__)
    logger.info("=" * 60)
    logger.info("Face Attendance Check Starting...")
    logger.info("=" * 60)

    # Apply command line overrides
    if args.device:
        config.detection.device = args.device
        logger.info(f"Device overridden: {args.device}")

    if args.no_display:
        config.visualization.enabled = False
        logger.info("Visualization disabled")

    if args.single_camera:
        # Disable the other camera
        other = "exit" if args.single_camera == "entry" else "entry"
        if other in config.cameras:
            config.cameras[other].enabled = False
        logger.info(f"Single camera mode: {args.single_camera}")

    # Handle signals
    monitor = None

    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}")
        if monitor:
            monitor.stop()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Run monitor
    try:
        monitor = EntranceMonitor(config)
        monitor.run()
    except EntranceMonitorError as e:
        logger.error(f"Monitor error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
