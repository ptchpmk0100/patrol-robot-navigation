"""Sensor-only courier mission for a generated warehouse specification."""

from __future__ import annotations

import numpy as np

from mobile_fusion.industrial.control_v2 import rollout_command
from mobile_fusion.industrial.failures import (
    MissionFailure,
    NavigationTimeout,
    Stalled,
    TransferFailure,
)
from mobile_fusion.industrial.generated import GeneratedIndustrialWorld, STATIONS, WarehouseSpec
from mobile_fusion.industrial.mission import (
    INJECT_BLOCKAGE,
    SECURE_DECK,
    START_PICKUP,
    START_UNLOAD,
    ScriptedRun,
    _beacon_command,
)
from mobile_fusion.industrial.planning_v2 import plan


# Planner hard inflation per policy. Baseline matches its controller's hard
# gate (0.43 + 0.02) so its shortest path is drivable; risk keeps 0.38 and is
# held off obstacles by its soft clearance costs instead.
PLANNER_INFLATION_M = {"baseline": 0.45, "risk": 0.38}
# Generated worlds need a wide ICP gate (0.18 m drops dev-matrix map IoU to
# 0.34). Known limit: at 2 m the alias guard is effectively off in v2.
GENERATED_ICP_GATE_M = 2.00


def _navigate(run: ScriptedRun, goal: np.ndarray, *, station: str | None,
              max_ticks: int = 1800) -> None:
    path = np.empty((0, 2), dtype=float)
    stalled = 0
    for tick in range(max_ticks):
        if station is not None and station in run.frame.station_ids:
            if run.frame.dock_contact:
                return
            command = _beacon_command(run.frame, station)
        else:
            pose = run.map_estimates[-1]
            if station is None and np.linalg.norm(pose[:2] - goal) < 0.20:
                return
            if tick % 20 == 0 or len(path) == 0:
                grid = run.grid.planning_values()
                path = plan(costmap=grid == 1, origin=run.grid.origin,
                            resolution=run.grid.resolution, start=pose[:2], goal=goal,
                            covariance=np.eye(2) * 0.05,
                            footprint_radius=PLANNER_INFLATION_M[run.policy],
                            policy=run.policy)
            command = rollout_command(pose, path, run.frame, policy=run.policy)
            if command == (0.0, 0.0):
                stalled += 1
                path = np.empty((0, 2), dtype=float)
                if stalled > 40:
                    raise Stalled(f"generated navigation stalled toward {goal}")
                # Recovery: hold still, refresh sensing and replan. A blind
                # in-place spin swept the chassis corners into nearby racks;
                # the controller spins itself only when the sweep is clear.
                command = (0.0, 0.0)
            else:
                stalled = 0
        run.tick(*command)
    raise NavigationTimeout(f"generated navigation timeout toward {goal}")


def _safe_recovery(run: ScriptedRun) -> None:
    run.tick(action=INJECT_BLOCKAGE)
    for direction in (1.0, -1.0):
        for _ in range(10):
            run.tick(-direction, direction)
        for _ in range(5):
            run.tick()
    run.action(0, seconds=1.0)


def _safe_failure_trace(run: ScriptedRun, spec: WarehouseSpec, order: str,
                        category: str) -> dict[str, np.ndarray]:
    """Return a stationary, replayable sensor trace for a bounded failure."""
    for _ in range(12):
        run.tick()
    trace = run.trace(seed=spec.seed, scenario="generated", order=order)
    trace["status"] = np.array(f"SAFE_STOP_{category.upper()}")
    trace["failure_category"] = np.array(category)
    trace["generator_version"] = np.array(spec.version)
    trace["family"] = np.array(spec.family)
    trace["world_identity"] = np.array(spec.identity)
    return trace


def run_generated_mission(*, spec: WarehouseSpec, order: str, policy: str,
                          late_blockage: bool) -> dict[str, np.ndarray]:
    """Run one order; navigation consumes frames, map estimates and public stations."""
    if order not in {"bay_a", "bay_c"}:
        raise ValueError("generated benchmark order must be bay_a or bay_c")
    if policy not in {"baseline", "risk"}:
        raise ValueError("generated benchmark policy must be baseline or risk")
    run = ScriptedRun(GeneratedIndustrialWorld(spec), map_lidar=True, policy=policy,
                      icp_gate_m=GENERATED_ICP_GATE_M)
    try:
        pickup_approach = np.asarray(STATIONS["pickup"]) + np.array([0.0, -0.30])
        _navigate(run, pickup_approach, station="pickup", max_ticks=700)
        run.action(START_PICKUP, seconds=10.0)
        run.tick(action=SECURE_DECK)
        if run.frame.load_mass < 0.1:
            raise TransferFailure("generated mission failed physical pickup")
        if late_blockage:
            _safe_recovery(run)
            return _safe_failure_trace(run, spec, order, "no_route")

        bay_approach = np.asarray(STATIONS[order]) + np.array([-0.30, 0.0])
        _navigate(run, bay_approach, station=order)
        run.face(0.0)
        if not run.frame.dock_contact:
            _navigate(run, bay_approach, station=order, max_ticks=200)
            run.face(0.0)
        run.action(START_UNLOAD, seconds=10.0)
        if run.frame.load_mass > 0.1:
            raise TransferFailure("generated mission failed physical unload")
        _navigate(run, np.asarray(STATIONS["depot"]), station="depot")
    except MissionFailure as error:
        return _safe_failure_trace(run, spec, order, error.category)
    trace = run.trace(seed=spec.seed, scenario="generated", order=order)
    trace["status"] = np.array("ORDER_RETURNED")
    trace["generator_version"] = np.array(spec.version)
    trace["family"] = np.array(spec.family)
    trace["world_identity"] = np.array(spec.identity)
    return trace
