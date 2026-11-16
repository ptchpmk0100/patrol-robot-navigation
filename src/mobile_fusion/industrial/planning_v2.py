"""Footprint-aware deterministic A* for baseline and risk policies."""

from __future__ import annotations

import heapq
import math

import numpy as np

from mobile_fusion.industrial.failures import NoRoute


NEIGHBORS = (
    (-1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (1, 0, 1.0),
    (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
    (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
)


def _cell(point: np.ndarray, origin: np.ndarray,
          resolution: float) -> tuple[int, int]:
    column, row = np.floor((point - origin) / resolution).astype(int)
    return int(row), int(column)


def _point(cell: tuple[int, int], origin: np.ndarray,
           resolution: float) -> np.ndarray:
    row, column = cell
    return origin + resolution * np.array([column + 0.5, row + 0.5])


def _inflate(occupied: np.ndarray, radius: float, resolution: float) -> np.ndarray:
    radius_cells = math.ceil(radius / resolution)
    if radius_cells <= 0:
        return occupied.copy()
    height, width = occupied.shape
    padded = np.pad(occupied, radius_cells, constant_values=True)
    return np.logical_or.reduce([
        padded[row:row + height, column:column + width]
        for row in range(2 * radius_cells + 1)
        for column in range(2 * radius_cells + 1)
        if math.hypot(row - radius_cells, column - radius_cells) * resolution <= radius
    ])


def _open_endpoint(blocked: np.ndarray, occupied: np.ndarray,
                   endpoint: tuple[int, int], radius: float,
                   resolution: float) -> None:
    """Keep a valid dock pose connected without clearing measured solids."""
    radius_cells = math.ceil(radius / resolution)
    row, column = endpoint
    for dr in range(-radius_cells, radius_cells + 1):
        for dc in range(-radius_cells, radius_cells + 1):
            neighbor = row + dr, column + dc
            if (math.hypot(dr, dc) * resolution <= radius and
                    0 <= neighbor[0] < blocked.shape[0] and
                    0 <= neighbor[1] < blocked.shape[1] and
                    not occupied[neighbor]):
                blocked[neighbor] = False


def _clearance(occupied: np.ndarray, resolution: float) -> np.ndarray:
    """Conservative grid distance from occupied cell centers."""
    if not np.any(occupied):
        return np.full(occupied.shape, np.inf, dtype=float)
    distance = np.full(occupied.shape, np.inf, dtype=float)
    distance[occupied] = 0.0
    reached = occupied.copy()
    for layer in range(1, max(occupied.shape) + 1):
        padded = np.pad(reached, 1, constant_values=False)
        expanded = np.logical_or.reduce([
            padded[row:row + reached.shape[0], column:column + reached.shape[1]]
            for row in range(3) for column in range(3)
        ])
        newly_reached = expanded & ~reached
        if not np.any(newly_reached):
            break
        distance[newly_reached] = layer * resolution
        reached = expanded
        if np.all(reached):
            break
    return distance


def _validate_inputs(*, costmap, origin, resolution, start, goal,
                     covariance, footprint_radius, policy):
    occupied = np.asarray(costmap, dtype=bool)
    map_origin = np.asarray(origin, dtype=float)
    source = np.asarray(start, dtype=float)
    target = np.asarray(goal, dtype=float)
    pose_covariance = np.asarray(covariance, dtype=float)
    if occupied.ndim != 2 or min(occupied.shape) < 3:
        raise ValueError("costmap must be a two-dimensional occupancy array")
    if map_origin.shape != (2,) or source.shape != (2,) or target.shape != (2,):
        raise ValueError("origin, start and goal must be planar coordinates")
    if pose_covariance.shape != (2, 2) or not np.isfinite(pose_covariance).all():
        raise ValueError("covariance must be a finite 2x2 matrix")
    if np.min(np.linalg.eigvalsh(pose_covariance)) <= 0:
        raise ValueError("covariance must be positive definite")
    if not np.isfinite([resolution, footprint_radius]).all() or resolution <= 0 or footprint_radius <= 0:
        raise ValueError("resolution and footprint radius must be positive")
    if policy not in {"baseline", "risk"}:
        raise ValueError("policy must be baseline or risk")
    return occupied, map_origin, source, target, pose_covariance


def plan(*, costmap, origin, resolution: float, start, goal, covariance,
         footprint_radius: float, policy: str) -> np.ndarray:
    """Return a coordinate path using only the supplied estimated map and pose."""
    occupied, map_origin, source_point, target_point, pose_covariance = _validate_inputs(
        costmap=costmap, origin=origin, resolution=resolution, start=start, goal=goal,
        covariance=covariance, footprint_radius=footprint_radius, policy=policy)
    source = _cell(source_point, map_origin, resolution)
    target = _cell(target_point, map_origin, resolution)
    height, width = occupied.shape
    if any(not (0 <= row < height and 0 <= column < width)
           for row, column in (source, target)):
        raise ValueError("start or goal lies outside the costmap")

    blocked = _inflate(occupied, footprint_radius, resolution)
    _open_endpoint(blocked, occupied, source, footprint_radius, resolution)
    _open_endpoint(blocked, occupied, target, footprint_radius, resolution)
    uncertainty = math.sqrt(float(np.max(np.linalg.eigvalsh(pose_covariance))))
    risk_scale = 1.5 + 4.0 * uncertainty
    obstacle_clearance = (_clearance(occupied, resolution)
                          if policy == "risk" else None)

    frontier: list[tuple[float, float, int, int]] = [(0.0, 0.0, *source)]
    cost = {source: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    while frontier:
        _, current_cost, row, column = heapq.heappop(frontier)
        current = row, column
        if current_cost > cost.get(current, math.inf):
            continue
        if current == target:
            cells = [current]
            while cells[-1] != source:
                cells.append(parent[cells[-1]])
            cells.reverse()
            path = np.asarray([_point(cell, map_origin, resolution) for cell in cells])
            path[0] = source_point
            path[-1] = target_point
            return path
        for dr, dc, step_scale in NEIGHBORS:
            neighbor = row + dr, column + dc
            if not (0 <= neighbor[0] < height and 0 <= neighbor[1] < width):
                continue
            if blocked[neighbor]:
                continue
            step_cost = step_scale * resolution
            if policy == "risk":
                assert obstacle_clearance is not None
                free_margin = max(obstacle_clearance[neighbor] - footprint_radius,
                                  resolution)
                step_cost *= 1.0 + risk_scale / free_margin
            candidate = current_cost + step_cost
            if candidate >= cost.get(neighbor, math.inf):
                continue
            cost[neighbor] = candidate
            parent[neighbor] = current
            heuristic = math.hypot(target[0] - neighbor[0],
                                    target[1] - neighbor[1]) * resolution
            heapq.heappush(frontier, (candidate + heuristic, candidate, *neighbor))
    raise NoRoute("no footprint-feasible route")
