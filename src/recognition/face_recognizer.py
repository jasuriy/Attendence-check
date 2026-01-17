"""Face recognition module combining detection and identity matching."""

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import time

import numpy as np

from src.detection.face_detector import FaceDetector, FaceDetection
from src.recognition.identity_db import IdentityDatabase
from src.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RecognitionResult:
    """Result of face recognition."""
    track_id: int
    identity: Optional[str]
    confidence: float
    face_detected: bool
    face_bbox: Optional[List[float]] = None
    embedding: Optional[np.ndarray] = None


@dataclass
class FaceCapture:
    """Captured face for best-shot selection."""
    face_crop: np.ndarray  # Cropped face region only (not full frame)
    face_bbox_in_crop: List[float]  # Face bbox relative to crop
    landmarks_in_crop: np.ndarray  # Landmarks relative to crop
    confidence: float
    embedding: Optional[np.ndarray]
    timestamp: float
    quality_score: float


class FaceRecognizer:
    """
    Face recognition pipeline with best-shot selection.

    Captures multiple face samples during crossing events and selects
    the best quality face for recognition.
    """

    def __init__(
        self,
        model_name: str = "buffalo_l",
        detection_threshold: float = 0.5,
        similarity_threshold: float = 0.4,
        identity_db_path: str = "data/identities.pkl",
        capture_window: int = 15,
        device: str = "cuda:0"
    ):
        """
        Initialize face recognizer.

        Args:
            model_name: InsightFace model name
            detection_threshold: Face detection confidence threshold
            similarity_threshold: Identity matching threshold
            identity_db_path: Path to identity database
            capture_window: Frames to capture face around crossing
            device: Inference device
        """
        self.similarity_threshold = similarity_threshold
        self.capture_window = capture_window

        # Initialize components
        self._face_detector = FaceDetector(
            model_name=model_name,
            detection_threshold=detection_threshold,
            device=device
        )

        self._identity_db = IdentityDatabase(db_path=identity_db_path)

        # Face capture buffers per track: {track_id: deque of FaceCapture}
        self._capture_buffers: Dict[int, deque] = {}

        # Cache of recognized identities: {track_id: (identity, confidence, timestamp)}
        self._identity_cache: Dict[int, Tuple[str, float, float]] = {}
        self._cache_ttl = 30.0  # Seconds to keep cached identity

    def detect_face(
        self,
        frame: np.ndarray,
        person_bbox: Optional[List[float]] = None
    ) -> Optional[FaceDetection]:
        """
        Detect face in frame or person region.

        Args:
            frame: BGR image
            person_bbox: Optional person bounding box

        Returns:
            FaceDetection or None
        """
        if person_bbox:
            return self._face_detector.detect_in_region(frame, person_bbox)
        else:
            detections = self._face_detector.detect(frame)
            return detections[0] if detections else None

    def capture_face(
        self,
        track_id: int,
        frame: np.ndarray,
        person_bbox: List[float]
    ) -> Optional[FaceDetection]:
        """
        Capture and buffer face for a track.

        Call this every frame to build up face samples for best-shot selection.
        Only stores cropped face region to minimize memory usage.

        Args:
            track_id: Track identifier
            frame: BGR image
            person_bbox: Person bounding box

        Returns:
            FaceDetection if face found, None otherwise
        """
        # Initialize buffer if needed
        if track_id not in self._capture_buffers:
            self._capture_buffers[track_id] = deque(maxlen=self.capture_window)

        # Detect face in person region
        face = self._face_detector.detect_in_region(frame, person_bbox)

        if face:
            # Compute quality score
            quality = self._compute_face_quality(face, person_bbox)

            # Extract face crop with padding (memory efficient)
            face_crop, bbox_in_crop, landmarks_in_crop = self._extract_face_crop(
                frame, face.bbox, face.landmarks
            )

            if face_crop is not None:
                capture = FaceCapture(
                    face_crop=face_crop,
                    face_bbox_in_crop=bbox_in_crop,
                    landmarks_in_crop=landmarks_in_crop,
                    confidence=face.confidence,
                    embedding=face.embedding,
                    timestamp=time.time(),
                    quality_score=quality
                )
                self._capture_buffers[track_id].append(capture)

        return face

    def _extract_face_crop(
        self,
        frame: np.ndarray,
        face_bbox: List[float],
        landmarks: np.ndarray,
        padding_ratio: float = 0.3
    ) -> tuple:
        """
        Extract cropped face region with padding.

        Args:
            frame: Full BGR frame
            face_bbox: Face bounding box [x1, y1, x2, y2]
            landmarks: Facial landmarks
            padding_ratio: Padding around face as ratio of face size

        Returns:
            Tuple of (face_crop, bbox_in_crop, landmarks_in_crop)
        """
        x1, y1, x2, y2 = map(int, face_bbox)
        h, w = frame.shape[:2]

        # Add padding
        face_w, face_h = x2 - x1, y2 - y1
        pad_x = int(face_w * padding_ratio)
        pad_y = int(face_h * padding_ratio)

        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(w, x2 + pad_x)
        crop_y2 = min(h, y2 + pad_y)

        # Extract crop
        face_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()

        if face_crop.size == 0:
            return None, None, None

        # Adjust bbox to crop coordinates
        bbox_in_crop = [
            x1 - crop_x1,
            y1 - crop_y1,
            x2 - crop_x1,
            y2 - crop_y1
        ]

        # Adjust landmarks to crop coordinates
        landmarks_in_crop = landmarks.copy()
        landmarks_in_crop[:, 0] -= crop_x1
        landmarks_in_crop[:, 1] -= crop_y1

        return face_crop, bbox_in_crop, landmarks_in_crop

    def _compute_face_quality(
        self,
        face: FaceDetection,
        person_bbox: List[float]
    ) -> float:
        """
        Compute quality score for face selection.

        Higher score = better face for recognition.

        Args:
            face: Face detection
            person_bbox: Person bounding box

        Returns:
            Quality score 0-1
        """
        # Face size relative to person (larger face = closer = better)
        face_area = (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])
        person_area = (person_bbox[2] - person_bbox[0]) * (person_bbox[3] - person_bbox[1])
        size_ratio = min(face_area / (person_area + 1e-6), 0.5) * 2  # Normalize to 0-1

        # Detection confidence
        conf_score = face.confidence

        # Face position (centered in person bbox is better)
        face_cx = (face.bbox[0] + face.bbox[2]) / 2
        face_cy = (face.bbox[1] + face.bbox[3]) / 2
        person_cx = (person_bbox[0] + person_bbox[2]) / 2
        person_cy = (person_bbox[1] + person_bbox[3]) / 2

        # Distance from center (normalized)
        person_w = person_bbox[2] - person_bbox[0]
        person_h = person_bbox[3] - person_bbox[1]
        dx = abs(face_cx - person_cx) / (person_w / 2 + 1e-6)
        dy = abs(face_cy - person_cy) / (person_h / 2 + 1e-6)
        center_score = max(0, 1 - (dx + dy) / 2)

        # Weighted combination
        quality = size_ratio * 0.3 + conf_score * 0.5 + center_score * 0.2

        return quality

    def recognize_track(
        self,
        track_id: int,
        use_cache: bool = True
    ) -> RecognitionResult:
        """
        Recognize identity for a track using best captured face.

        Args:
            track_id: Track identifier
            use_cache: Whether to use cached identity

        Returns:
            RecognitionResult
        """
        # Check cache first
        if use_cache and track_id in self._identity_cache:
            identity, confidence, cache_time = self._identity_cache[track_id]
            if time.time() - cache_time < self._cache_ttl:
                return RecognitionResult(
                    track_id=track_id,
                    identity=identity,
                    confidence=confidence,
                    face_detected=True
                )

        # Get captured faces
        if track_id not in self._capture_buffers or len(self._capture_buffers[track_id]) == 0:
            return RecognitionResult(
                track_id=track_id,
                identity=None,
                confidence=0.0,
                face_detected=False
            )

        # Select best face based on quality score
        captures = list(self._capture_buffers[track_id])
        best_capture = max(captures, key=lambda c: c.quality_score)

        # Get embedding from capture
        embedding = best_capture.embedding

        if embedding is None:
            return RecognitionResult(
                track_id=track_id,
                identity=None,
                confidence=0.0,
                face_detected=True,
                face_bbox=best_capture.face_bbox_in_crop
            )

        # Search identity database
        identity, similarity = self._identity_db.recognize(
            embedding,
            threshold=self.similarity_threshold
        )

        # Cache result
        if identity:
            self._identity_cache[track_id] = (identity, similarity, time.time())

        return RecognitionResult(
            track_id=track_id,
            identity=identity,
            confidence=similarity,
            face_detected=True,
            face_bbox=best_capture.face_bbox_in_crop,
            embedding=embedding
        )

    def recognize_immediate(
        self,
        frame: np.ndarray,
        person_bbox: List[float],
        track_id: int
    ) -> RecognitionResult:
        """
        Immediately recognize a face without buffering.

        Use this for single-shot recognition.

        Args:
            frame: BGR image
            person_bbox: Person bounding box
            track_id: Track identifier

        Returns:
            RecognitionResult
        """
        # Detect face
        face = self._face_detector.detect_in_region(frame, person_bbox)

        if not face:
            return RecognitionResult(
                track_id=track_id,
                identity=None,
                confidence=0.0,
                face_detected=False
            )

        if face.embedding is None:
            return RecognitionResult(
                track_id=track_id,
                identity=None,
                confidence=0.0,
                face_detected=True,
                face_bbox=face.bbox
            )

        # Search identity database
        identity, similarity = self._identity_db.recognize(
            face.embedding,
            threshold=self.similarity_threshold
        )

        return RecognitionResult(
            track_id=track_id,
            identity=identity,
            confidence=similarity,
            face_detected=True,
            face_bbox=face.bbox,
            embedding=face.embedding
        )

    def clear_track(self, track_id: int) -> None:
        """
        Clear captured faces and cache for a track.

        Call when track is deleted/lost.

        Args:
            track_id: Track identifier
        """
        if track_id in self._capture_buffers:
            del self._capture_buffers[track_id]
        if track_id in self._identity_cache:
            del self._identity_cache[track_id]

    def cleanup_stale_tracks(self, active_track_ids: set) -> None:
        """
        Remove data for tracks that no longer exist.

        Args:
            active_track_ids: Set of currently active track IDs
        """
        stale_buffer_ids = set(self._capture_buffers.keys()) - active_track_ids
        stale_cache_ids = set(self._identity_cache.keys()) - active_track_ids

        for track_id in stale_buffer_ids:
            del self._capture_buffers[track_id]
        for track_id in stale_cache_ids:
            del self._identity_cache[track_id]

    def get_identity_db(self) -> IdentityDatabase:
        """Get the identity database instance."""
        return self._identity_db

    def add_identity(
        self,
        name: str,
        embedding: np.ndarray,
        metadata: Optional[Dict] = None
    ) -> bool:
        """
        Add a new identity to the database.

        Args:
            name: Person's name
            embedding: Face embedding
            metadata: Optional metadata

        Returns:
            True if successful
        """
        return self._identity_db.add_identity(name, embedding, metadata)

    def list_identities(self) -> List[str]:
        """Get list of registered identities."""
        return self._identity_db.list_identities()
