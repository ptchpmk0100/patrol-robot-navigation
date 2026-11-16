"""Adjacent LiDAR scan registration without access to simulator pose."""

from __future__ import annotations

import numpy as np

from mobile_fusion.warehouse import LIDAR_MAX_M, SensorFrame


class ScanMatcher:
    def __init__(self) -> None:
        self._previous_points: np.ndarray | None = None

    @staticmethod
    def _points(pose: np.ndarray, frame: SensorFrame) -> np.ndarray:
        valid = (frame.lidar_ranges > 0.05) & (frame.lidar_ranges < LIDAR_MAX_M - 0.01)
        bearings = pose[2] + frame.lidar_angles[valid]
        return pose[:2] + np.column_stack((np.cos(bearings), np.sin(bearings))) * frame.lidar_ranges[valid, None]

    def correct(self, predicted_pose: np.ndarray, frame: SensorFrame) -> np.ndarray:
        corrected = predicted_pose.copy()
        current = self._points(corrected, frame)
        if self._previous_points is not None and len(current) >= 16 and len(self._previous_points) >= 16:
            for _ in range(3):
                difference = self._previous_points[None, :, :] - current[:, None, :]
                squared = np.sum(difference * difference, axis=2)
                nearest = np.argmin(squared, axis=1)
                residual = difference[np.arange(len(current)), nearest]
                accepted = squared[np.arange(len(current)), nearest] < 0.18 ** 2
                if np.count_nonzero(accepted) < 16:
                    break
                update = np.median(residual[accepted], axis=0)
                update = np.clip(update, -0.04, 0.04)
                corrected[:2] += update
                current += update
                if np.linalg.norm(update) < 0.002:
                    break
        self._previous_points = self._points(corrected, frame)
        return corrected
