"""Kalman filter for object tracking with bounding box state estimation."""

import numpy as np
from typing import Tuple


class KalmanFilter:
    """
    Kalman filter for tracking bounding boxes in image space.

    State vector: [x, y, a, h, vx, vy, va, vh]
    - x, y: center position of bounding box
    - a: aspect ratio (width / height)
    - h: height of bounding box
    - vx, vy, va, vh: velocities of above

    Measurement vector: [x, y, a, h]
    """

    def __init__(self):
        """Initialize Kalman filter matrices."""
        # State dimension (8) and measurement dimension (4)
        self.ndim = 4
        self.dt = 1.0  # Time step

        # State transition matrix F
        # Models constant velocity motion
        self._motion_mat = np.eye(2 * self.ndim, 2 * self.ndim)
        for i in range(self.ndim):
            self._motion_mat[i, self.ndim + i] = self.dt

        # Measurement matrix H
        # Maps state to measurement (extracts position, ignores velocity)
        self._update_mat = np.eye(self.ndim, 2 * self.ndim)

        # Motion uncertainty weights (process noise)
        # These control how much we trust the motion model
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

        # Measurement uncertainty weights
        self._std_weight_measurement = 1.0 / 20

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create track from unassociated measurement.

        Args:
            measurement: Bounding box [x, y, a, h] where (x, y) is center,
                        a is aspect ratio, h is height

        Returns:
            Tuple of (mean, covariance) representing initial state
        """
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        # Initial covariance - high uncertainty for velocity
        std = [
            2 * self._std_weight_position * measurement[3],  # x
            2 * self._std_weight_position * measurement[3],  # y
            1e-2,                                             # a (aspect ratio)
            2 * self._std_weight_position * measurement[3],  # h
            10 * self._std_weight_velocity * measurement[3], # vx
            10 * self._std_weight_velocity * measurement[3], # vy
            1e-5,                                             # va
            10 * self._std_weight_velocity * measurement[3], # vh
        ]
        covariance = np.diag(np.square(std))

        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run Kalman filter prediction step.

        Args:
            mean: Current state mean (8-dimensional)
            covariance: Current state covariance (8x8)

        Returns:
            Tuple of (predicted_mean, predicted_covariance)
        """
        # Process noise covariance Q
        std_pos = [
            self._std_weight_position * mean[3],  # x
            self._std_weight_position * mean[3],  # y
            1e-2,                                  # a
            self._std_weight_position * mean[3],  # h
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],  # vx
            self._std_weight_velocity * mean[3],  # vy
            1e-5,                                  # va
            self._std_weight_velocity * mean[3],  # vh
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        # Predict: x' = F * x, P' = F * P * F^T + Q
        mean = np.dot(self._motion_mat, mean)
        covariance = np.linalg.multi_dot([
            self._motion_mat, covariance, self._motion_mat.T
        ]) + motion_cov

        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project state distribution to measurement space.

        Args:
            mean: State mean (8-dimensional)
            covariance: State covariance (8x8)

        Returns:
            Tuple of (projected_mean, projected_covariance) in measurement space
        """
        # Measurement noise covariance R
        std = [
            self._std_weight_measurement * mean[3],  # x
            self._std_weight_measurement * mean[3],  # y
            1e-1,                                     # a
            self._std_weight_measurement * mean[3],  # h
        ]
        innovation_cov = np.diag(np.square(std))

        # Project: z = H * x, S = H * P * H^T + R
        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot([
            self._update_mat, covariance, self._update_mat.T
        ]) + innovation_cov

        return mean, covariance

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run Kalman filter update step.

        Args:
            mean: Predicted state mean (8-dimensional)
            covariance: Predicted state covariance (8x8)
            measurement: Measurement [x, y, a, h]

        Returns:
            Tuple of (updated_mean, updated_covariance)
        """
        # Project to measurement space
        projected_mean, projected_cov = self.project(mean, covariance)

        # Compute Kalman gain: K = P * H^T * S^-1
        chol_factor = np.linalg.cholesky(projected_cov)
        kalman_gain = np.linalg.lstsq(
            chol_factor,
            np.linalg.lstsq(
                chol_factor,
                np.dot(covariance, self._update_mat.T).T,
                rcond=None
            )[0].T,
            rcond=None
        )[0].T

        # Update: x = x + K * (z - H * x), P = (I - K * H) * P
        innovation = measurement - projected_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot([
            kalman_gain, projected_cov, kalman_gain.T
        ])

        return new_mean, new_covariance

    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
        only_position: bool = False
    ) -> np.ndarray:
        """
        Compute Mahalanobis distance between state and measurements.

        Used for gating unlikely associations during matching.

        Args:
            mean: State mean (8-dimensional)
            covariance: State covariance (8x8)
            measurements: Array of measurements (Nx4)
            only_position: If True, only use x, y for distance

        Returns:
            Array of squared Mahalanobis distances (N,)
        """
        projected_mean, projected_cov = self.project(mean, covariance)

        if only_position:
            projected_mean = projected_mean[:2]
            projected_cov = projected_cov[:2, :2]
            measurements = measurements[:, :2]

        # Compute Mahalanobis distance
        cholesky = np.linalg.cholesky(projected_cov)
        d = measurements - projected_mean
        z = np.linalg.lstsq(cholesky, d.T, rcond=None)[0]
        squared_maha = np.sum(z * z, axis=0)

        return squared_maha


def bbox_to_xyah(bbox: np.ndarray) -> np.ndarray:
    """
    Convert bounding box from [x1, y1, x2, y2] to [cx, cy, a, h].

    Args:
        bbox: Bounding box [x1, y1, x2, y2]

    Returns:
        Converted box [center_x, center_y, aspect_ratio, height]
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2
    cy = y1 + h / 2
    a = w / h if h > 0 else 0
    return np.array([cx, cy, a, h])


def xyah_to_bbox(xyah: np.ndarray) -> np.ndarray:
    """
    Convert bounding box from [cx, cy, a, h] to [x1, y1, x2, y2].

    Args:
        xyah: Bounding box [center_x, center_y, aspect_ratio, height]

    Returns:
        Converted box [x1, y1, x2, y2]
    """
    cx, cy, a, h = xyah
    w = a * h
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return np.array([x1, y1, x2, y2])
