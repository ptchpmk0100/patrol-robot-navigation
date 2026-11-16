"""Sensor-only warehouse mission trace at the public command-line seam."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from mobile_fusion.warehouse import DEFAULT_DELIVERY_GOAL, WarehouseWorld
from mobile_fusion.mapping import OccupancyGrid
from mobile_fusion.scan_match import ScanMatcher
from mobile_fusion.navigation import cell_at, select_frontier, shortest_path, wheel_command


COMMAND_DT = 0.1
WHEEL_RADIUS_M = 0.065  # Effective travel radius measured in the T0 drive.
DEPOT_POSE = np.array([-3.0, -3.0, 0.0], dtype=float)


def sensor_trace(*, seed: int, variant: str, policy: str = "risk",
                 map_lidar: bool = False) -> dict[str, np.ndarray]:
    world = WarehouseWorld(seed=seed, variant=variant)
    initial_frame = world.observe()  # Establish the initial encoder reading.
    grid = OccupancyGrid() if map_lidar else None
    matcher = ScanMatcher() if map_lidar and policy == "risk" else None
    if grid is not None:
        grid.integrate(DEPOT_POSE, initial_frame)
    if matcher is not None:
        matcher.correct(DEPOT_POSE, initial_frame)
    if map_lidar:
        segments = [(3.0, 3.0, 32.0), (-2.0, 2.0, 3.0),
                    (3.0, 3.0, 32.0), (-2.0, 2.0, 3.0),
                    (3.0, 3.0, 32.0), (-2.0, 2.0, 3.0),
                    (3.0, 3.0, 32.0)]
        commands = np.concatenate([
            np.tile(np.array([[left, right]]), (round(duration / COMMAND_DT), 1))
            for left, right, duration in segments
        ])
    else:
        commands = np.tile(np.array([[3.0, 3.0]]), (100, 1))
    estimates = [DEPOT_POSE.copy()]
    for left, right in commands:
        world.drive(left=float(left), right=float(right), seconds=COMMAND_DT)
        frame = world.observe()
        previous = estimates[-1]
        distance = WHEEL_RADIUS_M * float(np.mean(frame.wheel_delta))
        heading = previous[2] + frame.gyro_z * COMMAND_DT
        estimates.append(np.array([
            previous[0] + distance * math.cos(heading),
            previous[1] + distance * math.sin(heading),
            heading,
        ]))
        if matcher is not None and len(estimates) % 10 == 0:
            estimates[-1] = matcher.correct(estimates[-1], frame)
        if grid is not None and len(estimates) % 10 == 0:
            grid.integrate(estimates[-1], frame)
    trace = {
        "commands": commands,
        "dt": np.array(COMMAND_DT),
        "estimates": np.asarray(estimates),
        "status": np.array("SENSOR_TRACE"),
    }
    if grid is not None:
        trace.update(occupancy=grid.values(), map_origin=grid.origin,
                     map_resolution=np.array(grid.resolution))
    return trace


def explore_trace(*, seed: int, variant: str,
                  delivery_goal: np.ndarray | None = None,
                  record_visuals: bool = False) -> dict[str, np.ndarray]:
    world = WarehouseWorld(seed=seed, variant=variant)
    frame = world.observe()
    grid = OccupancyGrid()
    grid.integrate(DEPOT_POSE, frame)
    matcher = ScanMatcher()
    matcher.correct(DEPOT_POSE, frame)
    estimates = [DEPOT_POSE.copy()]
    commands: list[tuple[float, float]] = []
    target: np.ndarray | None = None
    route: list[np.ndarray] = []
    tried: set[tuple[int, int]] = set()
    phase = "EXPLORE"
    status = "MISSION_TIMEOUT"
    map_frames: list[np.ndarray] = []
    route_frames: list[np.ndarray] = []
    phase_frames: list[str] = []
    variance_frames: list[float] = []
    pose_variance = 0.05 ** 2  # Preview uncertainty proxy, not calibrated NEES.
    for step in range(2400):
        pose = estimates[-1]
        if step % 10 == 0:
            coverage = float(np.mean(grid.values() != -1))
            if phase == "EXPLORE" and coverage >= 0.5:
                phase = "RETURN_EXPLORE"
                target = None
            if phase == "RETURN_EXPLORE" and np.linalg.norm(pose[:2] - DEPOT_POSE[:2]) < 0.22:
                if delivery_goal is None:
                    status = "EXPLORED_AND_RETURNED"
                    break
                phase = "DELIVER"
                target = None
            if phase == "DELIVER" and np.linalg.norm(pose[:2] - delivery_goal) < 0.25:
                phase = "RETURN_DELIVERY"
                target = None
            if phase == "RETURN_DELIVERY" and np.linalg.norm(pose[:2] - DEPOT_POSE[:2]) < 0.22:
                status = "DELIVERED_AND_RETURNED"
                break
            if phase in {"RETURN_EXPLORE", "RETURN_DELIVERY"}:
                target = DEPOT_POSE[:2]
            elif phase == "DELIVER":
                target = delivery_goal
            elif target is None or np.linalg.norm(pose[:2] - target) < 0.25:
                if target is not None:
                    tried.add(cell_at(grid, target))
                target = select_frontier(grid, pose, tried)
            route = shortest_path(grid, pose[:2], target) if target is not None else []
            if not route and phase == "EXPLORE":
                if target is not None:
                    tried.add(cell_at(grid, target))
                target = None
            if not route and phase != "EXPLORE":
                status = "SAFE_STOP_NO_ROUTE"
                break
            if record_visuals:
                route_mask = np.zeros_like(grid.seen, dtype=np.uint8)
                for waypoint in route:
                    row, col = cell_at(grid, waypoint)
                    route_mask[row, col] = 1
                map_frames.append(grid.values().copy())
                route_frames.append(route_mask)
                phase_frames.append(phase)
                variance_frames.append(pose_variance)
        left, right = wheel_command(pose, route, frame.lidar_ranges)
        commands.append((left, right))
        world.drive(left=left, right=right, seconds=COMMAND_DT)
        frame = world.observe()
        distance = WHEEL_RADIUS_M * float(np.mean(frame.wheel_delta))
        pose_variance += (0.002 + 0.03 * abs(distance)) ** 2
        heading = pose[2] + frame.gyro_z * COMMAND_DT
        next_pose = np.array([pose[0] + distance * math.cos(heading),
                              pose[1] + distance * math.sin(heading), heading])
        if (step + 1) % 10 == 0:
            next_pose = matcher.correct(next_pose, frame)
            pose_variance = max(0.02 ** 2, pose_variance * 0.8)
            grid.integrate(next_pose, frame)
        estimates.append(next_pose)
    if not commands:
        commands.append((0.0, 0.0))
        estimates.append(estimates[-1].copy())
    trace = {
        "commands": np.asarray(commands),
        "dt": np.array(COMMAND_DT),
        "estimates": np.asarray(estimates),
        "occupancy": grid.values(),
        "map_origin": grid.origin,
        "map_resolution": np.array(grid.resolution),
        "status": np.array(status),
    }
    if record_visuals:
        trace.update(map_frames=np.asarray(map_frames),
                     route_frames=np.asarray(route_frames),
                     phase_frames=np.asarray(phase_frames),
                     pose_variance_frames=np.asarray(variance_frames))
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--stage", choices=["sensor", "map", "explore", "full"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--goal-x", type=float, default=float(DEFAULT_DELIVERY_GOAL[0]))
    parser.add_argument("--goal-y", type=float, default=float(DEFAULT_DELIVERY_GOAL[1]))
    args = parser.parse_args()
    if args.variant not in {"simple", "collision_probe"}:
        parser.error(f"unsupported warehouse variant: {args.variant}")
    if args.policy not in {"risk", "baseline", "odom"}:
        parser.error(f"unsupported policy: {args.policy}")
    if args.stage in {"explore", "full"}:
        goal = np.array([args.goal_x, args.goal_y]) if args.stage == "full" else None
        trace = explore_trace(seed=args.seed, variant=args.variant,
                              delivery_goal=goal)
    else:
        trace = sensor_trace(seed=args.seed, variant=args.variant, policy=args.policy,
                             map_lidar=args.stage == "map")
    np.savez_compressed(args.output, **trace)


if __name__ == "__main__":
    main()
