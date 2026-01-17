"""Person detection module using YOLOv8."""

from typing import List, NamedTuple, Optional
from pathlib import Path

import numpy as np

from src.core.exceptions import ModelLoadError, DetectionError
from src.core.logger import get_logger

logger = get_logger(__name__)


class Detection(NamedTuple):
    """Single detection result."""
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int


class PersonDetector:
    """
    YOLOv8-based person detection.

    Detects people in video frames and returns bounding boxes
    with confidence scores.
    """

    PERSON_CLASS_ID = 0  # COCO class ID for person

    def __init__(
        self,
        model_path: str = "yolov8s.pt",
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.45,
        device: str = "cuda:0",
        input_size: int = 640
    ):
        """
        Initialize person detector.

        Args:
            model_path: Path to YOLO model weights
            confidence_threshold: Minimum confidence for detections
            nms_threshold: Non-maximum suppression threshold
            device: Device to run inference on ('cuda:0' or 'cpu')
            input_size: Model input size
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.device = device
        self.input_size = input_size

        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load YOLO model."""
        try:
            from ultralytics import YOLO

            logger.info(f"Loading YOLO model: {self.model_path}")

            self._model = YOLO(self.model_path)

            # Move to device
            if "cuda" in self.device:
                try:
                    self._model.to(self.device)
                    logger.info(f"Model loaded on {self.device}")
                except Exception as e:
                    logger.warning(f"Failed to load on GPU, falling back to CPU: {e}")
                    self.device = "cpu"
            else:
                logger.info("Model loaded on CPU")

            # Warmup inference
            dummy_input = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
            self._model.predict(dummy_input, verbose=False)
            logger.info("Model warmup complete")

        except ImportError:
            raise ModelLoadError(
                "ultralytics package not installed. "
                "Install with: pip install ultralytics"
            )
        except Exception as e:
            raise ModelLoadError(f"Failed to load YOLO model: {e}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect persons in frame.

        Args:
            frame: BGR image as numpy array

        Returns:
            List of Detection objects for persons only
        """
        if self._model is None:
            raise DetectionError("Model not loaded")

        try:
            results = self._model.predict(
                frame,
                conf=self.confidence_threshold,
                iou=self.nms_threshold,
                classes=[self.PERSON_CLASS_ID],  # Only detect persons
                verbose=False,
                imgsz=self.input_size
            )

            detections = []

            if results and len(results) > 0:
                result = results[0]

                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)

                    for bbox, conf, cls_id in zip(boxes, confidences, class_ids):
                        detections.append(Detection(
                            bbox=bbox.tolist(),
                            confidence=float(conf),
                            class_id=int(cls_id)
                        ))

            return detections

        except Exception as e:
            raise DetectionError(f"Detection failed: {e}")

    def detect_with_features(self, frame: np.ndarray) -> tuple:
        """
        Detect persons and return raw results for tracking.

        Args:
            frame: BGR image as numpy array

        Returns:
            Tuple of (detections, features) where features can be used for ReID
        """
        detections = self.detect(frame)

        # Convert to format expected by trackers: [[x1, y1, x2, y2, conf], ...]
        det_array = np.array([
            [*d.bbox, d.confidence] for d in detections
        ]) if detections else np.empty((0, 5))

        return detections, det_array

    def get_model_info(self) -> dict:
        """Get model information."""
        return {
            "model_path": self.model_path,
            "device": self.device,
            "input_size": self.input_size,
            "confidence_threshold": self.confidence_threshold,
            "nms_threshold": self.nms_threshold
        }
