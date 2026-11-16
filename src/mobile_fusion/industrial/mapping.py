"""Sensor-only occupancy mapping and adjacent-scan translation correction."""

from __future__ import annotations

import math

import numpy as np

from mobile_fusion.industrial.world import IndustrialSensorFrame, LIDAR_MAX_M


class IndustrialGrid:
    def __init__(self) -> None:
        self.origin = np.array([-10.0, -7.0])
        self.resolution = 0.2
        self.log_odds = np.zeros((70, 100), dtype=np.float32)
        self.seen = np.zeros_like(self.log_odds, dtype=bool)

    def _cells(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cols = np.floor((x - self.origin[0]) / self.resolution).astype(int)
        rows = np.floor((y - self.origin[1]) / self.resolution).astype(int)
        valid = ((rows >= 0) & (rows < self.seen.shape[0]) &
                 (cols >= 0) & (cols < self.seen.shape[1]))
        return rows, cols, valid

    def integrate(self, pose: np.ndarray, frame: IndustrialSensorFrame) -> None:
        for angle, measured in zip(frame.lidar_angles, frame.lidar_ranges, strict=True):
            length = float(np.clip(measured, 0, LIDAR_MAX_M))
            bearing = float(pose[2] + angle)
            distances = np.arange(0, length, self.resolution * 0.5)
            x = pose[0] + distances * math.cos(bearing)
            y = pose[1] + distances * math.sin(bearing)
            rows, cols, valid = self._cells(x, y)
            if np.any(valid):
                self.seen[rows[valid], cols[valid]] = True
                np.add.at(self.log_odds, (rows[valid], cols[valid]), -0.08)
            if length < LIDAR_MAX_M - 0.04:
                hx = np.array([pose[0] + length * math.cos(bearing)])
                hy = np.array([pose[1] + length * math.sin(bearing)])
                hit_row, hit_col, hit_valid = self._cells(hx, hy)
                if hit_valid[0]:
                    row, col = int(hit_row[0]), int(hit_col[0])
                    self.seen[row, col] = True
                    self.log_odds[row, col] += 1.5
                    # LiDAR sees the front face of an opaque shelf. A bounded
                    # rack-depth prior fills the unseen interior behind it;
                    # outer walls get only their known thin construction depth.
                    wall = abs(hx[0]) > 8.5 or abs(hy[0]) > 5.5
                    depth = 0.12 if wall else 0.45
                    behind = np.arange(0.15, depth + 0.01, 0.15)
                    bx = hx + behind * math.cos(bearing)
                    by = hy + behind * math.sin(bearing)
                    back_rows, back_cols, back_valid = self._cells(bx, by)
                    if np.any(back_valid):
                        self.seen[back_rows[back_valid], back_cols[back_valid]] = True
                        np.add.at(self.log_odds,
                                  (back_rows[back_valid], back_cols[back_valid]), 0.8)
        np.clip(self.log_odds, -4, 4, out=self.log_odds)

    def values(self) -> np.ndarray:
        grid = self.raw_values()
        hits = grid == 1
        padded = np.pad(hits, 1)
        inflated = np.logical_or.reduce([
            padded[row:row + hits.shape[0], col:col + hits.shape[1]]
            for row in range(3) for col in range(3)
        ])
        rows, cols = np.indices(inflated.shape)
        x = self.origin[0] + (cols + 0.5) * self.resolution
        y = self.origin[1] + (rows + 0.5) * self.resolution
        inflated &= (np.abs(x) <= 9.2) & (np.abs(y) <= 6.2)
        grid[inflated] = 1
        return grid

    def _values_at(self, occupied_threshold: float) -> np.ndarray:
        """Build one grid view from shared seen/free evidence."""
        grid = np.full(self.seen.shape, -1, dtype=np.int8)
        grid[self.seen] = 0
        grid[self.log_odds > occupied_threshold] = 1
        return grid

    def raw_values(self) -> np.ndarray:
        """Sensor occupancy before a planner applies its own footprint layer."""
        return self._values_at(0.4)

    def planning_values(self) -> np.ndarray:
        """Saturated repeated-hit evidence for global route selection.

        The rollout controller remains the collision authority for immediate
        LiDAR returns; the global planner only blocks cells whose bounded
        log-odds accumulator has effectively saturated.
        """
        return self._values_at(3.9)


class AdjacentScanMatcher:
    """Bounded translation ICP; gyro supplies yaw between nearby scans."""

    def __init__(self) -> None:
        self.previous: np.ndarray | None = None

    @staticmethod
    def _points(pose: np.ndarray, frame: IndustrialSensorFrame) -> np.ndarray:
        valid = ((frame.lidar_ranges > 0.05) &
                 (frame.lidar_ranges < LIDAR_MAX_M - 0.05))
        bearings = pose[2] + frame.lidar_angles[valid]
        return pose[:2] + np.column_stack((np.cos(bearings), np.sin(bearings))) * frame.lidar_ranges[valid, None]

    def correct(self, predicted: np.ndarray, frame: IndustrialSensorFrame) -> np.ndarray:
        pose = predicted.copy()
        current = self._points(pose, frame)
        if self.previous is not None and len(current) >= 16 and len(self.previous) >= 16:
            for _ in range(3):
                residuals = self.previous[None, :, :] - current[:, None, :]
                squared = np.sum(residuals * residuals, axis=2)
                nearest = np.argmin(squared, axis=1)
                accepted = squared[np.arange(len(current)), nearest] < 0.25 ** 2
                if np.count_nonzero(accepted) < 16:
                    break
                delta = np.median(residuals[np.arange(len(current)), nearest][accepted], axis=0)
                delta = np.clip(delta, -0.04, 0.04)
                pose[:2] += delta
                current += delta
                if np.linalg.norm(delta) < 0.002:
                    break
        self.previous = self._points(pose, frame)
        return pose

    def anchor(self, pose: np.ndarray, frame: IndustrialSensorFrame) -> None:
        self.previous = self._points(pose, frame)
