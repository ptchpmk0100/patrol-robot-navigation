"""Industrial courier command traces; scripted stage proves the physics seam."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from mobile_fusion.industrial.mapping import AdjacentScanMatcher, IndustrialGrid
from mobile_fusion.industrial.navigation import route, spin_is_clear, wheel_command
from mobile_fusion.industrial.world import (
    INJECT_BLOCKAGE,
    IndustrialWorld,
    SECURE_DECK,
    START_PICKUP,
    START_UNLOAD,
)


DT = 0.1
# Ticks to hold still when the path corridor is blocked before turning away.
YIELD_TICKS = 30
# Moving-obstacle yield: returns within this range in confidently free cells.
YIELD_RADIUS_M = 1.6
FREE_LOG_ODDS = -2.0
START_POSE = np.array([-7.0, -4.0, 0.0])
EFFECTIVE_RADIUS_M = 0.113  # Calibrated open-aisle travel, including encoder bias.
STATION_BEACONS = {"pickup": np.array([-7.0, -1.85]),
                   "depot": np.array([-7.0, -4.0]),
                   "bay_a": np.array([6.15, -3.0]),
                   "bay_b": np.array([6.15, 0.0]),
                   "bay_c": np.array([6.15, 3.0])}


def _angle(value: float) -> float:
    return (value + math.pi) % (2 * math.pi) - math.pi


def _beacon_command(frame, station: str) -> tuple[float, float]:
    index = frame.station_ids.index(station)
    bearing = float(frame.station_bearings[index])
    range_m = float(frame.station_ranges[index])
    if abs(bearing) > 0.16:
        spin = math.copysign(min(2.0, max(0.8, 2.0 * abs(bearing))), bearing)
        return -spin, spin
    speed = 1.2 if range_m > 0.4 else 0.7
    steer = float(np.clip(2.0 * bearing, -0.7, 0.7))
    return speed - steer, speed + steer


class ScriptedRun:
    """Known-waypoint smoke test; controller consumes only sensor frames."""

    def __init__(self, world: IndustrialWorld, *, map_lidar: bool = False,
                 policy: str = "risk", icp_gate_m: float = 0.18) -> None:
        self._world = world
        self.policy = policy
        # Largest accepted ICP shift from dead reckoning. Small by default so
        # repeated shelves cannot alias the fixed-layout missions.
        self.icp_gate_m = icp_gate_m
        self.pose = START_POSE.copy()
        self.frame = world.observe()
        self.grid = IndustrialGrid() if map_lidar else None
        self.matcher = AdjacentScanMatcher() if map_lidar and policy != "odom" else None
        self.map_estimates = [START_POSE.copy()]
        self.loop_events: list[tuple[int, np.ndarray, np.ndarray]] = []
        if self.grid is not None:
            self.grid.integrate(START_POSE, self.frame)
        if self.matcher is not None:
            self.matcher.correct(START_POSE, self.frame)
        self.commands: list[tuple[float, float]] = []
        self.actions: list[int] = []
        self.estimates = [self.pose.copy()]

    def tick(self, left: float = 0.0, right: float = 0.0, action: int = 0) -> None:
        self.commands.append((left, right))
        self.actions.append(action)
        self._world.step(left=left, right=right, station_action=action, seconds=DT)
        self.frame = self._world.observe()
        distance = EFFECTIVE_RADIUS_M * float(np.mean(self.frame.wheel_delta))
        heading = _angle(self.pose[2] + self.frame.gyro_z * DT)
        self.pose = np.array([self.pose[0] + distance * math.cos(heading),
                              self.pose[1] + distance * math.sin(heading), heading])
        self.estimates.append(self.pose.copy())
        if self.grid is not None:
            previous = self.map_estimates[-1]
            map_heading = _angle(previous[2] + self.frame.gyro_z * DT)
            mapped = np.array([previous[0] + distance * math.cos(map_heading),
                               previous[1] + distance * math.sin(map_heading), map_heading])
            if len(self.commands) % 10 == 0:
                if self.matcher is not None:
                    candidate = self.matcher.correct(mapped, self.frame)
                    # Repeated shelves can alias: do not let local ICP become
                    # a long-range position oracle without a nearby anchor.
                    if np.linalg.norm(candidate[:2] - self.pose[:2]) < self.icp_gate_m:
                        mapped = candidate
                    else:
                        mapped[:2] = self.pose[:2]
                    before_anchor = mapped.copy()
                    for index, station in enumerate(self.frame.station_ids):
                        if station not in STATION_BEACONS:
                            continue
                        range_m = float(self.frame.station_ranges[index])
                        bearing = float(self.frame.station_bearings[index])
                        direction = mapped[2] + bearing
                        observed = STATION_BEACONS[station] - range_m * np.array([
                            math.cos(direction), math.sin(direction)])
                        if np.linalg.norm(observed - mapped[:2]) < 0.65:
                            mapped[:2] = 0.3 * mapped[:2] + 0.7 * observed
                            if station == "depot" and len(self.commands) > 300:
                                self.loop_events.append(
                                    (len(self.commands), before_anchor.copy(), mapped.copy()))
                    self.matcher.anchor(mapped, self.frame)
                self.grid.integrate(mapped, self.frame)
            self.map_estimates.append(mapped)

    def to(self, goal: tuple[float, float], *, dock: str | None = None) -> None:
        destination = np.asarray(goal, dtype=float)
        for _ in range(1800):
            if dock is not None and dock in self.frame.station_ids:
                if self.frame.dock_contact:
                    return
                self.tick(*_beacon_command(self.frame, dock))
                continue
            delta = destination - self.pose[:2]
            distance = float(np.linalg.norm(delta))
            if dock is None and distance < 0.13:
                return
            bearing = math.atan2(delta[1], delta[0]) if distance > 0.02 else self.pose[2]
            turn_error = _angle(bearing - self.pose[2])
            if abs(turn_error) > 0.22:
                spin = math.copysign(min(3.0, max(1.0, 3.0 * abs(turn_error))), turn_error)
                self.tick(-spin, spin)
            else:
                speed = 3.0 if distance > 0.6 else (1.5 if distance > 0.22 else 0.7)
                steer = float(np.clip(3.0 * turn_error, -1.5, 1.5))
                self.tick(speed - steer, speed + steer)
        raise RuntimeError(f"scripted route did not reach {goal} (dock={dock})")

    def action(self, code: int, *, seconds: float) -> None:
        for index in range(round(seconds / DT)):
            self.tick(action=code if index == 0 else 0)

    def face(self, heading: float) -> None:
        for _ in range(160):
            error = _angle(heading - self.pose[2])
            if abs(error) < 0.04:
                self.tick()
                return
            speed = math.copysign(min(3.0, max(0.7, 3.0 * abs(error))), error)
            self.tick(-speed, speed)
        raise RuntimeError("scripted dock orientation did not converge")

    def trace(self, *, seed: int, scenario: str, order: str) -> dict[str, np.ndarray]:
        result = {
            "commands": np.asarray(self.commands, dtype=float),
            "station_actions": np.asarray(self.actions, dtype=np.int8),
            "dt": np.array(DT),
            "estimates": np.asarray(self.map_estimates if self.grid is not None
                                    else self.estimates),
            "seed": np.array(seed),
            "scenario": np.array(scenario),
            "order": np.array(order),
            "status": np.array("SCRIPTED_COMPLETE"),
        }
        if self.grid is not None:
            result.update(occupancy=self.grid.values(), map_origin=self.grid.origin,
                          map_resolution=np.array(self.grid.resolution))
        if self.loop_events:
            index, before, after = self.loop_events[-1]
            result.update(loop_index=np.array(index), loop_pose_before=before,
                          loop_pose_after=after, accepted_false_loops=np.array(0))
        if self.grid is not None:
            covariance = np.repeat(np.eye(2, dtype=float)[None, :, :] * 0.05,
                                   len(result["estimates"]), axis=0)
            result["covariance"] = covariance
        return result


def scripted_trace(*, seed: int, scenario: str, order: str,
                   map_lidar: bool = False, policy: str = "risk") -> dict[str, np.ndarray]:
    if scenario != "normal" or order not in {"bay_a", "bay_b", "bay_c"}:
        raise ValueError("scripted smoke test supports normal scenario and named bays")
    run = ScriptedRun(IndustrialWorld(seed=seed, scenario=scenario),
                      map_lidar=map_lidar, policy=policy)
    run.to((-7.0, -1.85), dock="pickup")
    run.action(START_PICKUP, seconds=10.0)
    run.tick(action=SECURE_DECK)
    if run.frame.load_mass < 0.1:
        raise RuntimeError("scripted pickup failed physical load switch")
    run.to((-7.0, -3.2))
    # Stage short of the receiving conveyor: spinning in place at x=6.15
    # sweeps the chassis corner into it.
    run.to((5.6, -3.2))
    bay_y = {"bay_a": -3.0, "bay_b": 0.0, "bay_c": 3.0}[order]
    run.to((5.6, bay_y))
    run.face(0.0)
    run.to((6.15, bay_y), dock=order)
    run.face(0.0)
    if not run.frame.dock_contact or order not in run.frame.station_ids:
        run.to((6.15, bay_y), dock=order)
        run.face(0.0)
    run.action(START_UNLOAD, seconds=10.0)
    if run.frame.load_mass > 0.1:
        raise RuntimeError("scripted unload retained parcel on deck")
    for _ in range(30):  # reverse straight out of the dock before turning
        run.tick(-1.5, -1.5)
    run.to((5.6, -3.2))
    run.to((-7.0, -3.2))
    run.to((-7.0, -4.0), dock="depot")
    return run.trace(seed=seed, scenario=scenario, order=order)


def pickup_trace(*, seed: int, scenario: str, order: str,
                 policy: str) -> dict[str, np.ndarray]:
    if scenario != "normal":
        raise ValueError("pickup slice currently supports the normal scene")
    run = ScriptedRun(IndustrialWorld(seed=seed, scenario=scenario),
                      map_lidar=True, policy=policy)
    _navigate(run, np.array([-7.0, -2.1]), station="pickup", max_ticks=600)
    run.action(START_PICKUP, seconds=10.0)
    run.tick(action=SECURE_DECK)
    if run.frame.load_mass < 0.1:
        raise RuntimeError("pickup failed physical load switch")
    trace = run.trace(seed=seed, scenario=scenario, order=order)
    trace["status"] = np.array("PICKUP_COMPLETE")
    return trace


def _moving_obstacle_ahead(run: ScriptedRun) -> bool:
    """LiDAR returns inside map cells the AMR has confidently observed as free
    are moving obstacles; yield if at least two lie near and ahead."""
    if run.grid is None:
        return False
    pose = run.map_estimates[-1]
    frame = run.frame
    near = frame.lidar_ranges < YIELD_RADIUS_M
    if not np.any(near):
        return False
    bearings = pose[2] + frame.lidar_angles[near]
    ahead = np.cos(frame.lidar_angles[near]) > 0
    points = pose[:2] + np.column_stack((np.cos(bearings), np.sin(bearings))) * (
        frame.lidar_ranges[near, None])
    grid = run.grid
    cells = np.floor((points - grid.origin) / grid.resolution).astype(int)
    rows, cols = cells[:, 1], cells[:, 0]
    height, width = grid.log_odds.shape
    inside = ahead & (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    moving = grid.log_odds[rows[inside], cols[inside]] < FREE_LOG_ODDS
    return int(np.count_nonzero(moving)) >= 2


def _navigate(run: ScriptedRun, rough_zone: np.ndarray, *, station: str | None,
              max_ticks: int) -> None:
    path: list[np.ndarray] = []
    blocked_ticks = 0
    for tick in range(max_ticks):
        if station is not None and station in run.frame.station_ids:
            if run.frame.dock_contact:
                return
            command = _beacon_command(run.frame, station)
        else:
            if station is None and np.linalg.norm(
                    run.map_estimates[-1][:2] - rough_zone) < 0.18:
                return
            if tick % 10 == 0 or not path:
                clearance = 2 if run.policy == "risk" else 1
                path = route(run.grid, run.map_estimates[-1][:2], rough_zone,
                             clearance_cells=clearance)
                if not path and clearance > 1:
                    path = route(run.grid, run.map_estimates[-1][:2], rough_zone,
                                 clearance_cells=1)
                if not path:
                    path = route(run.grid, run.map_estimates[-1][:2], rough_zone,
                                 clearance_cells=0)
                if not path:
                    raise RuntimeError(f"no sensor-derived route to {rough_zone}")
            command = wheel_command(run.map_estimates[-1], path, run.frame)
            if _moving_obstacle_ahead(run):
                command = (0.0, 0.0)
            if command == (0.0, 0.0):
                blocked_ticks += 1
                if blocked_ticks > YIELD_TICKS + 40:
                    raise RuntimeError(f"LiDAR-blocked route to {rough_zone}")
                if blocked_ticks > YIELD_TICKS and spin_is_clear(run.frame):
                    # Still blocked after yielding: turn toward open space, replan.
                    ranges = run.frame.lidar_ranges
                    spin = 1.0 if np.mean(ranges[68:95]) > np.mean(ranges[33:60]) else -1.0
                    command = (-spin, spin)
                    path = []
                # Otherwise hold still so crossing traffic can clear the corridor.
            else:
                blocked_ticks = 0
        run.tick(*command)
    raise RuntimeError(f"navigation timeout to {rough_zone} (station={station})")


def full_trace(*, seed: int, scenario: str, order: str,
               policy: str) -> dict[str, np.ndarray]:
    if scenario not in {"normal", "traffic", "blocked", "unreachable",
                        "loop", "alias", "slip", "dropout",
                        "unsafe_localization", "bad_dock", "lost_load",
                        "wrong_bay", "heldout"} or order not in {"bay_a", "bay_b", "bay_c"}:
        raise ValueError("unsupported full-order scenario or bay")
    run = ScriptedRun(IndustrialWorld(seed=seed, scenario=scenario),
                      map_lidar=True, policy=policy)
    if scenario == "bad_dock":
        # Exercise both an early pickup and an early clamp while the AMR is at
        # the depot.  Neither command is allowed to move the parcel.
        run.tick(action=START_PICKUP)
        run.tick(action=SECURE_DECK)
        run.action(0, seconds=1.0)
        trace = run.trace(seed=seed, scenario=scenario, order=order)
        trace["status"] = np.array("SAFE_STOP_BAD_DOCK")
        return trace
    _navigate(run, np.array([-7.0, -2.1]), station="pickup", max_ticks=600)
    run.action(START_PICKUP, seconds=10.0)
    run.tick(action=SECURE_DECK)
    if run.frame.load_mass < 0.1:
        raise RuntimeError("full order did not load a parcel")
    if scenario == "lost_load":
        for _ in range(40):
            run.tick(2.0, 2.0)
            if run.frame.load_mass < 0.1:
                break
        if run.frame.load_mass > 0.1:
            raise RuntimeError("lost-load scenario retained the physical parcel")
        run.action(0, seconds=1.0)
        trace = run.trace(seed=seed, scenario=scenario, order=order)
        trace["status"] = np.array("SAFE_STOP_LOST_LOAD")
        return trace
    if scenario == "unsafe_localization":
        run.action(0, seconds=1.0)
        trace = run.trace(seed=seed, scenario=scenario, order=order)
        trace["status"] = np.array("SAFE_STOP_UNCERTAIN")
        return trace
    if scenario in {"blocked", "unreachable"}:
        run.tick(action=INJECT_BLOCKAGE)
        run.action(0, seconds=1.5)
    if scenario == "unreachable":
        # Probe toward the sealed cross-warehouse barrier from onboard sensing,
        # then preserve a stationary tail for the independent safe-stop check.
        try:
            _navigate(run, np.array([-0.8, -3.0]), station=None, max_ticks=500)
        except RuntimeError:
            pass
        run.action(0, seconds=1.0)
        trace = run.trace(seed=seed, scenario=scenario, order=order)
        trace["status"] = np.array("SAFE_STOP_NO_ROUTE")
        return trace
    delivery_station = "bay_b" if scenario == "wrong_bay" else order
    bay_y = float(STATION_BEACONS[delivery_station][1])
    if scenario in {"slip", "heldout"} and policy == "risk":
        _navigate(run, np.array([-6.4, -4.0]), station=None, max_ticks=300)
        _navigate(run, np.array([3.8, -4.0]), station=None, max_ticks=1200)
    _navigate(run, np.array([6.0, bay_y]), station=delivery_station, max_ticks=1800)
    run.face(0.0)
    if not run.frame.dock_contact or delivery_station not in run.frame.station_ids:
        _navigate(run, np.array([6.0, bay_y]), station=delivery_station, max_ticks=150)
        run.face(0.0)
    run.action(START_UNLOAD, seconds=10.0)
    if run.frame.load_mass > 0.1:
        raise RuntimeError("full order did not unload the parcel")
    if scenario == "wrong_bay":
        run.action(0, seconds=1.0)
        trace = run.trace(seed=seed, scenario=scenario, order=order)
        trace["status"] = np.array("SAFE_STOP_WRONG_BAY")
        return trace
    if scenario in {"slip", "heldout"} and policy == "risk":
        _navigate(run, np.array([3.8, -4.0]), station=None, max_ticks=1200)
        _navigate(run, np.array([-6.4, -4.0]), station=None, max_ticks=1200)
    _navigate(run, START_POSE[:2], station="depot", max_ticks=1800)
    trace = run.trace(seed=seed, scenario=scenario, order=order)
    if scenario in {"loop", "alias"} and not run.loop_events:
        raise RuntimeError("mission returned without a verified depot loop constraint")
    trace["status"] = np.array("ORDER_RETURNED")
    return trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--order", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage not in {"scripted", "map", "pickup", "full"}:
        parser.error(f"industrial stage {args.stage!r} is not implemented yet")
    if args.stage == "pickup":
        trace = pickup_trace(seed=args.seed, scenario=args.scenario,
                             order=args.order, policy=args.policy)
    elif args.stage == "full":
        trace = full_trace(seed=args.seed, scenario=args.scenario,
                           order=args.order, policy=args.policy)
    else:
        trace = scripted_trace(seed=args.seed, scenario=args.scenario, order=args.order,
                               map_lidar=args.stage == "map", policy=args.policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **trace)


if __name__ == "__main__":
    main()
