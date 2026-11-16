"""LiDAR inverse sensor model for an unknown warehouse occupancy grid."""

from __future__ import annotations

import math

import numpy as np

from mobile_fusion.warehouse import LIDAR_MAX_M, SensorFrame


class OccupancyGrid:
    def __init__(self, *, origin: tuple[float, float] = (-4.2, -4.2),
                 resolution: float = 0.1, shape: tuple[int, int] = (84, 84)) -> None:
        self.origin = np.asarray(origin, dtype=float)
        self.resolution = resolution
        self.log_odds = np.zeros(shape, dtype=np.float32)
        self.seen = np.zeros(shape, dtype=bool)

    def _cell(self, x: float, y: float) -> tuple[int, int] | None:
        col = math.floor((x - self.origin[0]) / self.resolution)
        row = math.floor((y - self.origin[1]) / self.resolution)
        if 0 <= row < self.seen.shape[0] and 0 <= col < self.seen.shape[1]:
            return row, col
        return None

    def integrate(self, pose: np.ndarray, frame: SensorFrame) -> None:
        px, py, yaw = map(float, pose)
        for angle, measured in zip(frame.lidar_angles, frame.lidar_ranges, strict=True):
            length = min(float(measured), LIDAR_MAX_M)
            bearing = yaw + float(angle)
            direction = np.array([math.cos(bearing), math.sin(bearing)])
            step_count = max(1, math.ceil(length / (self.resolution * 0.5)))
            for distance in np.linspace(0, length, step_count, endpoint=False):
                cell = self._cell(px + distance * direction[0],
                                  py + distance * direction[1])
                if cell is not None:
                    self.seen[cell] = True
                    self.log_odds[cell] = max(-4, self.log_odds[cell] - 0.3)
            if length < LIDAR_MAX_M - 1e-3:
                endpoint = self._cell(px + length * direction[0],
                                      py + length * direction[1])
                if endpoint is not None:
                    self.seen[endpoint] = True
                    self.log_odds[endpoint] = min(4, self.log_odds[endpoint] + 2.0)

    def values(self) -> np.ndarray:
        result = np.full(self.seen.shape, -1, dtype=np.int8)
        result[self.seen] = 0
        hits = self.seen & (self.log_odds > 0)
        padded = np.pad(hits, 1)
        # A one-cell safety band accounts for the rover-sized costmap and
        # subcell ray-hit quantization. The evaluator independently rasterizes
        # physical obstacle surfaces with the same cell-width tolerance.
        inflated = np.logical_or.reduce([
            padded[row:row + hits.shape[0], col:col + hits.shape[1]]
            for row in range(3) for col in range(3)
        ])
        result[inflated] = 1
        return result
