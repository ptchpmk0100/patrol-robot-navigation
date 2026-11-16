"""Unknown-space A* and local LiDAR-aware wheel control for the AMR."""

from __future__ import annotations

import heapq
import math

import numpy as np

from mobile_fusion.industrial.mapping import IndustrialGrid
from mobile_fusion.industrial.world import IndustrialSensorFrame


# Chassis half-length 0.35 m + ~0.40 m braking at 3 rad/s on low traction;
# half-width 0.25 m + 0.12 m lateral margin.
STOP_CORRIDOR_LENGTH_M = 0.75
STOP_CORRIDOR_HALF_WIDTH_M = 0.37
# Slow down early when anything is near the path ahead.
CAUTION_CORRIDOR_LENGTH_M = 1.3
CAUTION_CORRIDOR_HALF_WIDTH_M = 0.6
# Turning in place sweeps the chassis corners out to 0.43 m from the centre.
SPIN_CLEARANCE_M = 0.45


def spin_is_clear(frame: IndustrialSensorFrame) -> bool:
    """True when no LiDAR return lies inside the in-place corner sweep."""
    return float(np.min(frame.lidar_ranges)) >= SPIN_CLEARANCE_M


def _cell(grid: IndustrialGrid, point: np.ndarray) -> tuple[int, int]:
    col, row = np.floor((point - grid.origin) / grid.resolution).astype(int)
    return int(row), int(col)


def _point(grid: IndustrialGrid, cell: tuple[int, int]) -> np.ndarray:
    row, col = cell
    return grid.origin + grid.resolution * np.array([col + 0.5, row + 0.5])


def route(grid: IndustrialGrid, start: np.ndarray,
          goal: np.ndarray, *, clearance_cells: int = 1) -> list[np.ndarray]:
    values = grid.values()
    source, target = _cell(grid, start), _cell(grid, goal)
    height, width = values.shape
    if any(not (0 <= row < height and 0 <= col < width)
           for row, col in (source, target)):
        return []
    occupied = values == 1
    if clearance_cells > 0:
        padded = np.pad(occupied, clearance_cells, constant_values=True)
        blocked = np.logical_or.reduce([
            padded[row:row + height, col:col + width]
            for row in range(2 * clearance_cells + 1)
            for col in range(2 * clearance_cells + 1)
        ])
    elif clearance_cells == 0:
        blocked = occupied.copy()
    else:
        raise ValueError("clearance_cells must be nonnegative")
    blocked[source] = False
    if blocked[target]:
        nearby = [tuple(map(int, cell)) for cell in np.argwhere(~blocked)
                  if math.hypot(cell[0] - target[0], cell[1] - target[1]) <= 3]
        if not nearby:
            return []
        target = min(nearby, key=lambda cell: math.hypot(
            cell[0] - target[0], cell[1] - target[1]))
    frontier = [(0.0, source)]
    g_cost = {source: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    while frontier:
        _, current = heapq.heappop(frontier)
        if current == target:
            cells = [current]
            while cells[-1] != source:
                cells.append(parent[cells[-1]])
            return [_point(grid, cell) for cell in reversed(cells)]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)):
            neighbor = (current[0] + dr, current[1] + dc)
            row, col = neighbor
            if not (0 <= row < height and 0 <= col < width) or blocked[neighbor]:
                continue
            step = math.hypot(dr, dc) * (2.5 if values[neighbor] == -1 else 1.0)
            alternative = g_cost[current] + step
            if alternative < g_cost.get(neighbor, math.inf):
                g_cost[neighbor] = alternative
                parent[neighbor] = current
                heuristic = math.hypot(target[0] - row, target[1] - col)
                heapq.heappush(frontier, (alternative + heuristic, neighbor))
    return []


def wheel_command(pose: np.ndarray, path: list[np.ndarray],
                  frame: IndustrialSensorFrame) -> tuple[float, float]:
    if not path:
        return 0.0, 0.0
    waypoint = path[-1]
    for point in path:
        if np.linalg.norm(point - pose[:2]) > 0.6:
            waypoint = point
            break
    delta = waypoint - pose[:2]
    heading = math.atan2(delta[1], delta[0])
    error = (heading - pose[2] + math.pi) % (2 * math.pi) - math.pi
    if abs(error) > 0.23:
        if not spin_is_clear(frame):
            return 0.0, 0.0
        spin = math.copysign(min(3.0, max(0.9, 3.0 * abs(error))), error)
        return -spin, spin
    # Footprint corridor in the robot frame (LiDAR angles are robot-relative).
    # A narrow forward cone missed traffic entering from the front corners.
    ahead_x = frame.lidar_ranges * np.cos(frame.lidar_angles)
    side_y = frame.lidar_ranges * np.sin(frame.lidar_angles)
    ahead = ahead_x > 0
    if np.any(ahead & (ahead_x < STOP_CORRIDOR_LENGTH_M) &
              (np.abs(side_y) < STOP_CORRIDOR_HALF_WIDTH_M)):
        return 0.0, 0.0
    caution = bool(np.any(ahead & (ahead_x < CAUTION_CORRIDOR_LENGTH_M) &
                          (np.abs(side_y) < CAUTION_CORRIDOR_HALF_WIDTH_M)))
    goal_distance = float(np.linalg.norm(path[-1] - pose[:2]))
    speed = 3.0 if goal_distance > 0.6 and not caution else 1.3
    steer = float(np.clip(3.0 * error, -1.4, 1.4))
    return speed - steer, speed + steer
