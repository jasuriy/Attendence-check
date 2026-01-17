"""Face detection module using InsightFace SCRFD."""

from typing import List, Optional, Tuple, NamedTuple
import numpy as np

from src.core.logger import get_logger
from src.core.exceptions import ModelLoadError, DetectionError

logger = get_logger(__name__)


class FaceDetection(NamedTuple):
    """Single face detection result."""
    bbox: List[float]           # [x1, y1, x2, y2] in original frame coordinates
    landmarks: np.ndarray       # 5 facial landmarks (5, 2)
    confidence: float           # Detection confidence
    embedding: Optional[np.ndarray] = None  # Face embedding if extracted


class FaceDetector:
    """
    InsightFace-based face detection.

    Uses SCRFD model from the buffalo_l model pack for fast and accurate
    face detection. Can detect faces within cropped person regions or
    full frames.
    """

    def __init__(
        self,
        model_name: str = "buffalo_l",
        detection_threshold: float = 0.5,
        device: str = "cuda:0"
    ):
        """
        Initialize face detector.

        Args:
            model_name: InsightFace model pack name
            detection_threshold: Minimum confidence for face detection
            device: Device for inference ('cuda:0' or 'cpu')
        """
        self.model_name = model_name
        self.detection_threshold = detection_threshold
        self.device = device

        self._app = None
        self._load_model()

    def _load_model(self) -> None:
        """Load InsightFace model."""
        try:
            from insightface.app import FaceAnalysis

            logger.info(f"Loading InsightFace model: {self.model_name}")

            # Set up providers based on device
            if "cuda" in self.device:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            else:
                providers = ['CPUExecutionProvider']

            self._app = FaceAnalysis(
                name=self.model_name,
                providers=providers
            )

            # Prepare with detection size
            # ctx_id: GPU ID (0 for first GPU, -1 for CPU)
            ctx_id = 0 if "cuda" in self.device else -1
            self._app.prepare(ctx_id=ctx_id, det_size=(640, 640))

            logger.info(f"InsightFace model loaded on {'GPU' if ctx_id >= 0 else 'CPU'}")

        except ImportError:
            raise ModelLoadError(
                "insightface package not installed. "
                "Install with: pip install insightface"
            )
        except Exception as e:
            raise ModelLoadError(f"Failed to load InsightFace model: {e}")

    def detect(self, frame: np.ndarray) -> List[FaceDetection]:
        """
        Detect faces in full frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            List of FaceDetection objects
        """
        if self._app is None:
            raise DetectionError("Model not loaded")

        try:
            # InsightFace expects BGR image
            faces = self._app.get(frame)

            detections = []
            for face in faces:
                if face.det_score >= self.detection_threshold:
                    detections.append(FaceDetection(
                        bbox=face.bbox.tolist(),
                        landmarks=face.kps,  # 5 keypoints
                        confidence=float(face.det_score),
                        embedding=face.embedding if hasattr(face, 'embedding') else None
                    ))

            return detections

        except Exception as e:
            raise DetectionError(f"Face detection failed: {e}")

    def detect_in_region(
        self,
        frame: np.ndarray,
        person_bbox: List[float],
        padding: float = 0.1
    ) -> Optional[FaceDetection]:
        """
        Detect face within a person bounding box region.

        Args:
            frame: Full BGR frame
            person_bbox: Person bounding box [x1, y1, x2, y2]
            padding: Padding ratio to add around person bbox

        Returns:
            Best FaceDetection in region, or None if no face found
        """
        if self._app is None:
            raise DetectionError("Model not loaded")

        # Extract and pad person region
        x1, y1, x2, y2 = map(int, person_bbox)
        h, w = frame.shape[:2]

        # Add padding
        pw = int((x2 - x1) * padding)
        ph = int((y2 - y1) * padding)

        x1 = max(0, x1 - pw)
        y1 = max(0, y1 - ph)
        x2 = min(w, x2 + pw)
        y2 = min(h, y2 + ph)

        # Crop region
        region = frame[y1:y2, x1:x2]

        if region.size == 0:
            return None

        try:
            # Detect faces in cropped region
            faces = self._app.get(region)

            if not faces:
                return None

            # Filter by threshold and find best face
            valid_faces = [f for f in faces if f.det_score >= self.detection_threshold]

            if not valid_faces:
                return None

            # Select best face (largest area or highest confidence)
            best_face = max(valid_faces, key=lambda f: self._face_score(f))

            # Convert bbox back to original frame coordinates
            bbox = best_face.bbox.copy()
            bbox[0] += x1
            bbox[1] += y1
            bbox[2] += x1
            bbox[3] += y1

            # Convert landmarks to original frame coordinates
            landmarks = best_face.kps.copy()
            landmarks[:, 0] += x1
            landmarks[:, 1] += y1

            return FaceDetection(
                bbox=bbox.tolist(),
                landmarks=landmarks,
                confidence=float(best_face.det_score),
                embedding=best_face.embedding if hasattr(best_face, 'embedding') else None
            )

        except Exception as e:
            logger.warning(f"Face detection in region failed: {e}")
            return None

    def _face_score(self, face) -> float:
        """
        Compute quality score for face selection.

        Combines detection confidence with face size.

        Args:
            face: InsightFace face object

        Returns:
            Quality score (higher is better)
        """
        # Face area
        bbox = face.bbox
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

        # Normalize area (assuming max face ~500x500)
        area_score = min(area / 250000, 1.0)

        # Combine with confidence
        return face.det_score * 0.7 + area_score * 0.3

    def get_embedding(self, face_detection: FaceDetection) -> Optional[np.ndarray]:
        """
        Get embedding from a face detection if available.

        Args:
            face_detection: FaceDetection object

        Returns:
            512-dimensional embedding or None
        """
        return face_detection.embedding

    def detect_and_embed(
        self,
        frame: np.ndarray,
        person_bbox: Optional[List[float]] = None
    ) -> Optional[FaceDetection]:
        """
        Detect face and extract embedding in one call.

        Args:
            frame: BGR image
            person_bbox: Optional person bbox to search within

        Returns:
            FaceDetection with embedding, or None
        """
        if person_bbox:
            detection = self.detect_in_region(frame, person_bbox)
        else:
            detections = self.detect(frame)
            detection = detections[0] if detections else None

        return detection
