"""Matching algorithms for multi-object tracking."""

import numpy as np
from typing import List, Tuple, Optional
import lap


def iou(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
    """
    Compute Intersection over Union between two bounding boxes.

    Args:
        bbox1: First box [x1, y1, x2, y2]
        bbox2: Second box [x1, y1, x2, y2]

    Returns:
        IoU value between 0 and 1
    """
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])

    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """
    Compute IoU between two sets of bounding boxes.

    Args:
        bboxes1: Array of boxes (N, 4) in [x1, y1, x2, y2] format
        bboxes2: Array of boxes (M, 4) in [x1, y1, x2, y2] format

    Returns:
        IoU matrix of shape (N, M)
    """
    if len(bboxes1) == 0 or len(bboxes2) == 0:
        return np.zeros((len(bboxes1), len(bboxes2)))

    # Expand dimensions for broadcasting
    # bboxes1: (N, 1, 4), bboxes2: (1, M, 4)
    bboxes1 = np.expand_dims(bboxes1, 1)
    bboxes2 = np.expand_dims(bboxes2, 0)

    # Intersection coordinates
    x1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    y1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    x2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    y2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])

    # Intersection area
    inter_w = np.maximum(0, x2 - x1)
    inter_h = np.maximum(0, y2 - y1)
    inter_area = inter_w * inter_h

    # Areas of individual boxes
    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])

    # Union area
    union_area = area1 + area2 - inter_area

    # IoU with safety check for division by zero
    iou_matrix = np.where(union_area > 0, inter_area / union_area, 0)

    return iou_matrix


def iou_distance(tracks: List, detections: np.ndarray) -> np.ndarray:
    """
    Compute cost matrix based on IoU distance.

    Args:
        tracks: List of track objects with bbox attribute
        detections: Detection boxes (N, 4) in [x1, y1, x2, y2] format

    Returns:
        Cost matrix (num_tracks, num_detections) where cost = 1 - IoU
    """
    if len(tracks) == 0 or len(detections) == 0:
        return np.zeros((len(tracks), len(detections)))

    track_boxes = np.array([t.bbox for t in tracks])
    iou_matrix = iou_batch(track_boxes, detections)

    # Convert IoU to cost (higher IoU = lower cost)
    cost_matrix = 1.0 - iou_matrix

    return cost_matrix


def linear_assignment(
    cost_matrix: np.ndarray,
    threshold: float = 0.7
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Solve linear assignment problem using LAP algorithm.

    Args:
        cost_matrix: Cost matrix (N, M) where N = tracks, M = detections
        threshold: Maximum cost to accept a match (costs above this are rejected)

    Returns:
        Tuple of:
            - matches: List of (track_idx, detection_idx) pairs
            - unmatched_tracks: List of unmatched track indices
            - unmatched_detections: List of unmatched detection indices
    """
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    # Pad cost matrix to be square if needed
    n_tracks, n_dets = cost_matrix.shape

    # Handle edge cases
    if n_tracks == 0:
        return [], [], list(range(n_dets))
    if n_dets == 0:
        return [], list(range(n_tracks)), []

    # Use lap for optimal assignment
    # lap.lapjv returns (cost, x, y) where x[i] is the column assigned to row i
    cost, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=threshold)

    matches = []
    unmatched_tracks = []
    unmatched_detections = list(range(n_dets))

    for track_idx, det_idx in enumerate(x):
        if det_idx >= 0 and det_idx < n_dets:
            if cost_matrix[track_idx, det_idx] <= threshold:
                matches.append((track_idx, det_idx))
                if det_idx in unmatched_detections:
                    unmatched_detections.remove(det_idx)
            else:
                unmatched_tracks.append(track_idx)
        else:
            unmatched_tracks.append(track_idx)

    return matches, unmatched_tracks, unmatched_detections


def fuse_score(cost_matrix: np.ndarray, detections: np.ndarray) -> np.ndarray:
    """
    Fuse detection confidence scores into cost matrix.

    Lower confidence detections get higher cost penalty.

    Args:
        cost_matrix: Original cost matrix (N, M)
        detections: Detection array (M, 5) with last column being confidence

    Returns:
        Fused cost matrix
    """
    if cost_matrix.size == 0 or len(detections) == 0:
        return cost_matrix

    # IoU similarity (1 - cost)
    iou_sim = 1.0 - cost_matrix

    # Detection scores (assuming last column is confidence)
    det_scores = detections[:, 4] if detections.shape[1] > 4 else np.ones(len(detections))

    # Fuse: multiply IoU similarity by detection score
    fused_sim = iou_sim * det_scores[np.newaxis, :]

    # Convert back to cost
    fused_cost = 1.0 - fused_sim

    return fused_cost


def embedding_distance(
    tracks: List,
    detections: List,
    embeddings: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Compute cost matrix based on embedding/appearance distance.

    Used for Re-ID based matching (optional in ByteTrack).

    Args:
        tracks: List of track objects with embedding attribute
        detections: List of detection objects
        embeddings: Optional detection embeddings (N, D)

    Returns:
        Cost matrix based on cosine distance
    """
    if len(tracks) == 0 or len(detections) == 0:
        return np.zeros((len(tracks), len(detections)))

    if embeddings is None:
        return np.zeros((len(tracks), len(detections)))

    # Get track embeddings
    track_embeddings = np.array([t.embedding for t in tracks if hasattr(t, 'embedding')])

    if len(track_embeddings) == 0:
        return np.zeros((len(tracks), len(detections)))

    # Normalize embeddings
    track_embeddings = track_embeddings / (np.linalg.norm(track_embeddings, axis=1, keepdims=True) + 1e-6)
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-6)

    # Cosine similarity
    similarity = np.dot(track_embeddings, embeddings.T)

    # Convert to cost (1 - similarity)
    cost_matrix = 1.0 - similarity

    return cost_matrix


def gate_cost_matrix(
    kalman_filter,
    cost_matrix: np.ndarray,
    tracks: List,
    detections: np.ndarray,
    gating_threshold: float = 9.4877  # Chi-square 95% with 4 DOF
) -> np.ndarray:
    """
    Apply gating to cost matrix using Mahalanobis distance.

    Sets cost to infinity for unlikely associations based on motion model.

    Args:
        kalman_filter: KalmanFilter instance
        cost_matrix: Original cost matrix (N, M)
        tracks: List of track objects
        detections: Detection measurements (M, 4) in [x, y, a, h] format
        gating_threshold: Maximum Mahalanobis distance (chi-square threshold)

    Returns:
        Gated cost matrix
    """
    gated_cost = cost_matrix.copy()

    for track_idx, track in enumerate(tracks):
        if not hasattr(track, 'mean') or not hasattr(track, 'covariance'):
            continue

        gating_distance = kalman_filter.gating_distance(
            track.mean, track.covariance, detections
        )

        # Set cost to infinity for gated associations
        gated_cost[track_idx, gating_distance > gating_threshold] = np.inf

    return gated_cost
