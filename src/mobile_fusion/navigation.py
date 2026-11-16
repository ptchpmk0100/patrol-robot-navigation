"""Frontier selection, known-free routing, and differential-wheel control."""

from __future__ import annotations

import heapq
import math

import numpy as np

from mobile_fusion.mapping import OccupancyGrid


def _dilate(mask: np.ndarray, cells: int) -> np.ndarray:
    padded = np.pad(mask, cells, constant_values=True)
    return np.logical_or.reduce([
        padded[row:row + mask.shape[0], col:col + mask.shape[1]]
        for row in range(2 * cells + 1) for col in range(2 * cells + 1)
    ])


def traversable(grid: OccupancyGrid) -> np.ndarray:
    values = grid.values()
    return (values == 0) & ~_dilate(values == 1, 2)


def cell_at(grid: OccupancyGrid, point: np.ndarray) -> tuple[int, int]:
    col = math.floor((float(point[0]) - grid.origin[0]) / grid.resolution)
    row = math.floor((float(point[1]) - grid.origin[1]) / grid.resolution)
    return row, col


def point_at(grid: OccupancyGrid, cell: tuple[int, int]) -> np.ndarray:
    row, col = cell
    return grid.origin + grid.resolution * np.array([col + 0.5, row + 0.5])


def shortest_path(grid: OccupancyGrid, start: np.ndarray,
                  goal: np.ndarray) -> list[np.ndarray]:
    free = traversable(grid)
    source = cell_at(grid, start)
    target = cell_at(grid, goal)
    if any(not (0 <= p[0] < free.shape[0] and 0 <= p[1] < free.shape[1])
           for p in (source, target)) or not free[source] or not free[target]:
        return []
    frontier = [(0.0, source)]
    distance = {source: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    while frontier:
        _, current = heapq.heappop(frontier)
        if current == target:
            path = [current]
            while path[-1] != source:
                path.append(parent[path[-1]])
            return [point_at(grid, cell) for cell in reversed(path)]
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbor = (current[0] + dr, current[1] + dc)
            if not (0 <= neighbor[0] < free.shape[0] and
                    0 <= neighbor[1] < free.shape[1] and free[neighbor]):
                continue
            alternative = distance[current] + 1
            if alternative < distance.get(neighbor, math.inf):
                distance[neighbor] = alternative
                parent[neighbor] = current
                heuristic = abs(neighbor[0] - target[0]) + abs(neighbor[1] - target[1])
                heapq.heappush(frontier, (alternative + heuristic, neighbor))
    return []


def select_frontier(grid: OccupancyGrid, pose: np.ndarray,
                    tried: set[tuple[int, int]]) -> np.ndarray | None:
    values = grid.values()
    free = traversable(grid)
    unknown = values == -1
    neighbor_unknown = np.zeros_like(unknown)
    neighbor_unknown[1:] |= unknown[:-1]
    neighbor_unknown[:-1] |= unknown[1:]
    neighbor_unknown[:, 1:] |= unknown[:, :-1]
    neighbor_unknown[:, :-1] |= unknown[:, 1:]
    candidates = np.argwhere(free & neighbor_unknown)
    ranked = []
    for row, col in candidates:
        cell = (int(row), int(col))
        if cell in tried:
            continue
        point = point_at(grid, cell)
        distance = float(np.linalg.norm(point - pose[:2]))
        if not 0.7 <= distance <= 3.0:
            continue
        gain = np.count_nonzero(unknown[max(0, row-5):row+6,
                                        max(0, col-5):col+6])
        heading = np.array([math.cos(pose[2]), math.sin(pose[2])])
        forward = float(np.dot(point - pose[:2], heading)) / distance
        ranked.append((float(gain) + 4 * forward - 2 * distance, cell, point))
    for _, cell, point in sorted(ranked, reverse=True):
        if shortest_path(grid, pose[:2], point):
            return point
        tried.add(cell)
    return None


def wheel_command(pose: np.ndarray, path: list[np.ndarray],
                  scan_ranges: np.ndarray) -> tuple[float, float]:
    if not path:
        return 0.0, 0.0
    # Follow the first waypoint at least 0.4 m ahead to avoid cell-to-cell
    # steering chatter, while the final waypoint remains the stopping target.
    waypoint = path[-1]
    for candidate in path:
        if np.linalg.norm(candidate - pose[:2]) >= 0.4:
            waypoint = candidate
            break
    delta = waypoint - pose[:2]
    desired = math.atan2(delta[1], delta[0])
    error = (desired - pose[2] + math.pi) % (2 * math.pi) - math.pi
    goal_distance = float(np.linalg.norm(path[-1] - pose[:2]))
    forward_clearance = float(np.min(scan_ranges[len(scan_ranges)//2-6:
                                                len(scan_ranges)//2+7]))
    velocity = min(0.18, 0.6 * goal_distance) if abs(error) < 0.5 else 0.0
    if forward_clearance < 0.4:
        velocity = 0.0
    turn_rate = float(np.clip(1.8 * error, -0.75, 0.75))
    left = velocity / 0.065 - turn_rate / (2 * 0.132)
    right = velocity / 0.065 + turn_rate / (2 * 0.132)
    return float(np.clip(left, -3, 3)), float(np.clip(right, -3, 3))
