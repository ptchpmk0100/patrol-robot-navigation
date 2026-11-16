"""Sensor-only short-horizon rollout control for generated warehouses."""

from __future__ import annotations

import math

import numpy as np

from mobile_fusion.industrial.world import IndustrialSensorFrame


WHEEL_RADIUS_M = 0.113
TRACK_WIDTH_M = 0.58
FOOTPRINT_RADIUS_M = 0.43
# Hard LiDAR margin beyond the footprint that every rollout must keep.
HARD_MARGIN_M = {"baseline": 0.02, "risk": 0.10}
# Soft preference for open space. Baseline keeps a small share so it does not
# drive into spots where no lattice command passes its own hard margin.
CLEARANCE_WEIGHT = {"baseline": 0.0875, "risk": 0.35}
# Wheel-speed lattice (rad/s). The rollout assumes the commanded speed is
# reached instantly, but the body slides (measured 0.25-0.4 m/s^2), so the top
# speed must keep its stopping distance inside the hard margins.
# Dev-matrix calibration (2026-11-16, 8 worlds, both policies 0 contacts):
#   <=3 rad/s: pairs 14/16, clearance gain 0.041 m (below the 0.05 guardrail)
#   <=4 rad/s: pairs 13/16, gain 0.091 m, time 1.01, path 1.04  <- chosen
#   <=6 rad/s: baseline collisions from momentum (stopping distance 0.6-0.9 m)
LATTICE_SPEEDS = (1.5, 3.0, 4.0)
LATTICE_STEERS = (-1.5, -0.75, 0.0, 0.75, 1.5)


def _angle(value: float) -> float:
    return (value + math.pi) % (2 * math.pi) - math.pi


def _lookahead(pose: np.ndarray, path: np.ndarray) -> np.ndarray:
    for point in path:
        if np.linalg.norm(point - pose[:2]) >= 0.75:
            return point
    return path[-1]


def _obstacle_points(pose: np.ndarray, frame: IndustrialSensorFrame) -> np.ndarray:
    valid = frame.lidar_ranges < 3.0
    bearings = pose[2] + frame.lidar_angles[valid]
    return pose[:2] + np.column_stack((np.cos(bearings), np.sin(bearings))) * (
        frame.lidar_ranges[valid, None])


def _rollout(pose: np.ndarray, left: float, right: float,
             *, horizon: float = 0.8, dt: float = 0.1) -> np.ndarray:
    state = pose.copy()
    positions = []
    linear = WHEEL_RADIUS_M * (left + right) / 2
    angular = WHEEL_RADIUS_M * (right - left) / TRACK_WIDTH_M
    for _ in range(round(horizon / dt)):
        state[2] = _angle(state[2] + angular * dt)
        state[0] += linear * math.cos(state[2]) * dt
        state[1] += linear * math.sin(state[2]) * dt
        positions.append(state.copy())
    return np.asarray(positions)


def rollout_command(pose: np.ndarray, path: np.ndarray,
                    frame: IndustrialSensorFrame, *, policy: str) -> tuple[float, float]:
    """Choose a collision-free wheel command from a fixed deterministic lattice."""
    route = np.asarray(path, dtype=float)
    if route.ndim != 2 or route.shape[1] != 2 or len(route) == 0:
        return 0.0, 0.0
    if policy not in {"baseline", "risk"}:
        raise ValueError("policy must be baseline or risk")
    target = _lookahead(pose, route)
    desired = math.atan2(target[1] - pose[1], target[0] - pose[0])
    heading_error = _angle(desired - pose[2])
    obstacles = _obstacle_points(pose, frame)
    required_clearance = FOOTPRINT_RADIUS_M + HARD_MARGIN_M[policy]
    nearest = (float(np.min(np.linalg.norm(obstacles - pose[:2], axis=1)))
               if len(obstacles) else 3.0)
    # Inside the hard margin no command can satisfy it, so only moves that never
    # close in and end farther away are allowed (escape instead of a trap).
    escaping = nearest < required_clearance
    # The rectangular chassis sweeps its corners out to FOOTPRINT_RADIUS_M when
    # it turns in place, so in-place spins need the full margin around it.
    if abs(heading_error) > 0.55 and not escaping:
        spin = math.copysign(min(3.0, max(0.9, 3.0 * abs(heading_error))),
                             heading_error)
        return -spin, spin

    candidates = []
    for speed in LATTICE_SPEEDS:
        for steer in LATTICE_STEERS:
            candidates.append((speed - steer, speed + steer))
    candidates.extend(((-1.0, 1.0), (1.0, -1.0), (0.0, 0.0),
                       # Reverse arcs let either policy back out of a tight spot.
                       (-2.0, -2.0), (-1.5, -2.5), (-2.5, -1.5)))
    best: tuple[float, tuple[float, float]] | None = None
    for left, right in candidates:
        trajectory = _rollout(pose, left, right)
        if len(obstacles):
            distances = np.min(np.linalg.norm(
                trajectory[:, None, :2] - obstacles[None, :, :], axis=2), axis=1)
            clearance = float(np.min(distances))
            endpoint_clearance = float(distances[-1])
        else:
            clearance = endpoint_clearance = 3.0
        if escaping:
            if clearance < nearest - 1e-3 or endpoint_clearance <= nearest + 1e-3:
                continue
        elif clearance < required_clearance:
            continue
        endpoint = trajectory[-1]
        endpoint_distance = float(np.linalg.norm(endpoint[:2] - target))
        endpoint_heading = abs(_angle(desired - endpoint[2]))
        goal_distance = float(np.linalg.norm(endpoint[:2] - route[-1]))
        clearance_cost = (CLEARANCE_WEIGHT[policy] /
                          max(clearance - FOOTPRINT_RADIUS_M, 0.05))
        reverse_penalty = 2.0 if left + right < 0 else 0.0
        stop_penalty = 1.5 if left == right == 0 else 0.0
        score = (2.0 * endpoint_distance + endpoint_heading +
                 0.15 * goal_distance + clearance_cost +
                 reverse_penalty + stop_penalty)
        item = score, (left, right)
        if best is None or item < best:
            best = item
    return (0.0, 0.0) if best is None else best[1]
