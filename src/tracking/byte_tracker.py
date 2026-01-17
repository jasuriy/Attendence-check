"""ByteTrack multi-object tracker implementation."""

from collections import deque
from enum import Enum
from typing import List, Optional, Tuple
import numpy as np

from src.tracking.kalman_filter import KalmanFilter, bbox_to_xyah, xyah_to_bbox
from src.tracking.matching import iou_distance, linear_assignment, fuse_score


class TrackState(Enum):
    """Track state enumeration."""
    TENTATIVE = 1   # New track, not yet confirmed
    CONFIRMED = 2   # Track has been confirmed
    DELETED = 3     # Track has been deleted


class Track:
    """
    Single object track with Kalman filter state.

    Attributes:
        track_id: Unique track identifier
        bbox: Current bounding box [x1, y1, x2, y2]
        confidence: Detection confidence
        state: Track state (tentative, confirmed, deleted)
        centroid_history: Deque of past centroid positions for line crossing
    """

    _next_id = 1  # Class variable for ID assignment

    def __init__(
        self,
        bbox: np.ndarray,
        confidence: float,
        kalman_filter: KalmanFilter,
        max_history: int = 30
    ):
        """
        Initialize a new track.

        Args:
            bbox: Initial bounding box [x1, y1, x2, y2]
            confidence: Detection confidence score
            kalman_filter: Shared Kalman filter instance
            max_history: Maximum centroid history length
        """
        self.track_id = Track._next_id
        Track._next_id += 1

        self._kalman_filter = kalman_filter
        self.confidence = confidence

        # Initialize Kalman filter state
        measurement = bbox_to_xyah(bbox)
        self.mean, self.covariance = kalman_filter.initiate(measurement)

        # Track state
        self.state = TrackState.TENTATIVE
        self.hits = 1           # Number of successful updates
        self.age = 0            # Frames since creation
        self.time_since_update = 0  # Frames since last update

        # Centroid history for line crossing detection
        self.centroid_history = deque(maxlen=max_history)
        self._update_centroid_history()

    @property
    def bbox(self) -> np.ndarray:
        """Get current bounding box from Kalman state."""
        return xyah_to_bbox(self.mean[:4])

    @property
    def centroid(self) -> Tuple[float, float]:
        """Get current centroid position."""
        bbox = self.bbox
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        return (cx, cy)

    def _update_centroid_history(self) -> None:
        """Add current centroid to history."""
        self.centroid_history.append(self.centroid)

    def predict(self) -> None:
        """Run Kalman filter prediction step."""
        self.mean, self.covariance = self._kalman_filter.predict(
            self.mean, self.covariance
        )
        self.age += 1
        self.time_since_update += 1
        self._update_centroid_history()

    def update(self, bbox: np.ndarray, confidence: float) -> None:
        """
        Update track with matched detection.

        Args:
            bbox: Matched detection box [x1, y1, x2, y2]
            confidence: Detection confidence
        """
        measurement = bbox_to_xyah(bbox)
        self.mean, self.covariance = self._kalman_filter.update(
            self.mean, self.covariance, measurement
        )

        self.confidence = confidence
        self.hits += 1
        self.time_since_update = 0

        # Update state
        if self.state == TrackState.TENTATIVE and self.hits >= 3:
            self.state = TrackState.CONFIRMED

        self._update_centroid_history()

    def mark_deleted(self) -> None:
        """Mark track as deleted."""
        self.state = TrackState.DELETED

    def is_tentative(self) -> bool:
        """Check if track is tentative."""
        return self.state == TrackState.TENTATIVE

    def is_confirmed(self) -> bool:
        """Check if track is confirmed."""
        return self.state == TrackState.CONFIRMED

    def is_deleted(self) -> bool:
        """Check if track is deleted."""
        return self.state == TrackState.DELETED

    @classmethod
    def reset_id_counter(cls) -> None:
        """Reset the track ID counter."""
        cls._next_id = 1


class ByteTracker:
    """
    ByteTrack multi-object tracker.

    Implements the ByteTrack algorithm with two-stage association:
    1. Match high-confidence detections with existing tracks
    2. Match low-confidence detections with remaining unmatched tracks
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        high_threshold: float = 0.5,
        low_threshold: float = 0.1,
        max_history: int = 30
    ):
        """
        Initialize ByteTracker.

        Args:
            max_age: Maximum frames to keep track without detection
            min_hits: Minimum detections before track is confirmed
            iou_threshold: IoU threshold for matching
            high_threshold: Confidence threshold for high-confidence detections
            low_threshold: Confidence threshold for low-confidence detections
            max_history: Maximum centroid history per track
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.max_history = max_history

        self.kalman_filter = KalmanFilter()
        self.tracks: List[Track] = []
        self.frame_count = 0

    def update(self, detections: np.ndarray) -> List[Track]:
        """
        Update tracker with new detections.

        Args:
            detections: Detection array (N, 5) with [x1, y1, x2, y2, confidence]

        Returns:
            List of active tracks (confirmed only)
        """
        self.frame_count += 1

        # Predict all tracks
        for track in self.tracks:
            track.predict()

        # Split detections by confidence
        if len(detections) > 0:
            high_mask = detections[:, 4] >= self.high_threshold
            low_mask = (detections[:, 4] >= self.low_threshold) & ~high_mask

            high_dets = detections[high_mask]
            low_dets = detections[low_mask]
        else:
            high_dets = np.empty((0, 5))
            low_dets = np.empty((0, 5))

        # Get confirmed and unconfirmed tracks
        confirmed_tracks = [t for t in self.tracks if t.is_confirmed()]
        unconfirmed_tracks = [t for t in self.tracks if t.is_tentative()]

        # --- First association: high-confidence detections with confirmed tracks ---
        if len(confirmed_tracks) > 0 and len(high_dets) > 0:
            cost_matrix = iou_distance(confirmed_tracks, high_dets[:, :4])
            cost_matrix = fuse_score(cost_matrix, high_dets)

            matches, unmatched_tracks, unmatched_dets = linear_assignment(
                cost_matrix, threshold=1 - self.iou_threshold
            )

            # Update matched tracks
            for track_idx, det_idx in matches:
                confirmed_tracks[track_idx].update(
                    high_dets[det_idx, :4],
                    high_dets[det_idx, 4]
                )

            # Get unmatched for next stage
            remaining_tracks = [confirmed_tracks[i] for i in unmatched_tracks]
            remaining_high_dets = high_dets[unmatched_dets]
        else:
            remaining_tracks = confirmed_tracks
            remaining_high_dets = high_dets

        # --- Second association: low-confidence detections with remaining tracks ---
        if len(remaining_tracks) > 0 and len(low_dets) > 0:
            cost_matrix = iou_distance(remaining_tracks, low_dets[:, :4])

            matches, unmatched_tracks, _ = linear_assignment(
                cost_matrix, threshold=1 - self.iou_threshold
            )

            # Update matched tracks
            for track_idx, det_idx in matches:
                remaining_tracks[track_idx].update(
                    low_dets[det_idx, :4],
                    low_dets[det_idx, 4]
                )

            # Tracks still unmatched after second association
            final_unmatched = [remaining_tracks[i] for i in unmatched_tracks]
        else:
            final_unmatched = remaining_tracks

        # --- Third association: remaining high-conf detections with unconfirmed tracks ---
        if len(unconfirmed_tracks) > 0 and len(remaining_high_dets) > 0:
            cost_matrix = iou_distance(unconfirmed_tracks, remaining_high_dets[:, :4])

            matches, unmatched_tracks, unmatched_dets = linear_assignment(
                cost_matrix, threshold=1 - self.iou_threshold
            )

            # Update matched unconfirmed tracks
            for track_idx, det_idx in matches:
                unconfirmed_tracks[track_idx].update(
                    remaining_high_dets[det_idx, :4],
                    remaining_high_dets[det_idx, 4]
                )

            # Delete unmatched unconfirmed tracks
            for track_idx in unmatched_tracks:
                unconfirmed_tracks[track_idx].mark_deleted()

            # Remaining detections for new tracks
            new_det_indices = unmatched_dets
        else:
            # Delete all unconfirmed tracks if no detections to match
            for track in unconfirmed_tracks:
                track.mark_deleted()
            new_det_indices = list(range(len(remaining_high_dets)))

        # --- Create new tracks from unmatched high-confidence detections ---
        for det_idx in new_det_indices:
            det = remaining_high_dets[det_idx]
            new_track = Track(
                bbox=det[:4],
                confidence=det[4],
                kalman_filter=self.kalman_filter,
                max_history=self.max_history
            )
            self.tracks.append(new_track)

        # --- Mark old tracks as deleted ---
        for track in final_unmatched:
            if track.time_since_update > self.max_age:
                track.mark_deleted()

        # --- Remove deleted tracks ---
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        # --- Return confirmed tracks ---
        return [t for t in self.tracks if t.is_confirmed()]

    def get_all_tracks(self) -> List[Track]:
        """Get all tracks including tentative."""
        return [t for t in self.tracks if not t.is_deleted()]

    def reset(self) -> None:
        """Reset tracker state."""
        self.tracks = []
        self.frame_count = 0
        Track.reset_id_counter()
