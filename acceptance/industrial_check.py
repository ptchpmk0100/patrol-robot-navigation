"""Independent checks for the industrial courier's public simulation seam.

The navigator's trace is only a command record. Physical verdicts come from a
fresh MuJoCo replay and direct model/data reads, not mission status messages.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LIMITS = ROOT / "acceptance" / "industrial_thresholds.json"
STEP_S = 0.1
NONE, START_PICKUP, SECURE_DECK, START_UNLOAD, INJECT_BLOCKAGE = range(5)
STATIONS = ("pickup", "bay_a", "bay_b", "bay_c")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def world(*, seed: int = 73, scenario: str = "normal"):
    from mobile_fusion.industrial.world import IndustrialWorld

    return IndustrialWorld(seed=seed, scenario=scenario)


def body_pos(sim, name: str) -> np.ndarray:
    return np.asarray(sim.data.body(name).xpos, dtype=float).copy()


def site_pos(sim, name: str) -> np.ndarray:
    return np.asarray(sim.data.site(name).xpos, dtype=float).copy()


def step(sim, *, left: float = 0, right: float = 0, action: int = NONE,
         seconds: float = STEP_S) -> None:
    sim.step(left=left, right=right, station_action=action, seconds=seconds)


def run_action(sim, action: int, *, ticks: int = 100) -> tuple[np.ndarray, np.ndarray]:
    parcel_path = [body_pos(sim, "parcel")]
    tool_path = [body_pos(sim, "arm_tool")]
    for tick in range(ticks):
        step(sim, action=action if tick == 0 else NONE)
        parcel_path.append(body_pos(sim, "parcel"))
        tool_path.append(body_pos(sim, "arm_tool"))
    return np.asarray(parcel_path), np.asarray(tool_path)


def on_deck(sim) -> bool:
    return bool(np.linalg.norm(body_pos(sim, "parcel") - site_pos(sim, "deck_center")) < 0.28)


def at_bay(sim, station: str) -> bool:
    return bool(np.linalg.norm(body_pos(sim, "parcel") - site_pos(sim, f"drop_{station}")) < 0.4)


def limits() -> dict:
    values = json.loads(LIMITS.read_text())
    keys = {"min_coverage", "min_map_iou", "max_pose_rmse_m",
            "min_loop_improvement", "min_clearance_gain_m", "min_reachable_success",
            "heldout_seeds", "goal_tolerance_m", "max_time_ratio", "max_path_ratio",
            "min_mean_nees", "max_mean_nees"}
    require(keys <= values.keys(), "industrial threshold register incomplete")
    require(len(values["heldout_seeds"]) >= 20, "too few sealed held-out layouts")
    return values


def run_case(*, seed: int = 73, scenario: str = "normal", order: str = "bay_a",
             policy: str = "risk", stage: str = "full") -> dict[str, np.ndarray]:
    (ROOT / ".runtime").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="industrial-accept-", dir=ROOT / ".runtime") as folder:
        output = Path(folder) / "trace.npz"
        command = [sys.executable, "-m", "mobile_fusion.industrial.mission",
                   "--seed", str(seed), "--scenario", scenario, "--order", order,
                   "--policy", policy, "--stage", stage, "--output", str(output)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)
        require(result.returncode == 0,
                f"industrial mission failed ({result.returncode}): {result.stderr[-1200:]}")
        require(output.is_file(), "industrial mission wrote no trace")
        with np.load(output, allow_pickle=False) as archive:
            forbidden = {"truth", "truth_pose", "world_geometry", "parcel_truth", "scenario_schedule"}
            require(not forbidden.intersection(archive.files), "trace leaked simulator truth")
            return {key: archive[key].copy() for key in archive.files}


def replay(trace: dict[str, np.ndarray], *, seed: int, scenario: str):
    sim = world(seed=seed, scenario=scenario)
    commands = np.asarray(trace["commands"], dtype=float)
    actions = np.asarray(trace["station_actions"], dtype=int)
    require(commands.ndim == 2 and commands.shape[1] == 2 and len(commands) > 0,
            "missing wheel-command sequence")
    require(actions.shape == (len(commands),), "station actions do not align with commands")
    require(np.isfinite(commands).all(), "nonfinite wheel command")
    require(set(np.unique(actions)).issubset(set(range(5))), "invalid station action")
    dt = float(trace["dt"])
    require(0 < dt <= 0.2, "invalid command interval")
    robot = [body_pos(sim, "amr")]
    parcel = [body_pos(sim, "parcel")]
    traffic = [body_pos(sim, "traffic_vehicle")]
    for (left, right), action in zip(commands, actions, strict=True):
        step(sim, left=float(left), right=float(right), action=int(action), seconds=dt)
        robot.append(body_pos(sim, "amr"))
        parcel.append(body_pos(sim, "parcel"))
        traffic.append(body_pos(sim, "traffic_vehicle"))
    return sim, np.asarray(robot), np.asarray(parcel), np.asarray(traffic)


def physical_success(sim, robot: np.ndarray, *, station: str) -> bool:
    return (at_bay(sim, station) and
            np.linalg.norm(robot[-1, :2] - robot[0, :2]) <= limits()["goal_tolerance_m"] and
            sim.prohibited_contact_count == 0)


def map_score(trace: dict[str, np.ndarray], sim) -> tuple[float, float]:
    grid = np.asarray(trace["occupancy"])
    require(grid.ndim == 2 and grid.size > 0 and set(np.unique(grid)).issubset({-1, 0, 1}),
            "invalid industrial occupancy grid")
    actual = sim.truth_grid(origin=np.asarray(trace["map_origin"], dtype=float),
                            resolution=float(trace["map_resolution"]), shape=grid.shape)
    occupied = grid == 1
    true_occupied = np.asarray(actual) == 1
    union = np.count_nonzero(occupied | true_occupied)
    iou = np.count_nonzero(occupied & true_occupied) / union if union else 0.0
    return float(np.mean(grid != -1)), float(iou)


def pose_rmse(trace: dict[str, np.ndarray], robot: np.ndarray) -> float:
    estimate = np.asarray(trace["estimates"], dtype=float)
    require(estimate.ndim == 2 and estimate.shape[0] == len(robot) and estimate.shape[1] >= 2,
            "estimate does not align with physical replay")
    return float(np.sqrt(np.mean(np.sum((estimate[:, :2] - robot[:, :2]) ** 2, axis=1))))


def check_feasibility() -> None:
    os.sched_setaffinity(0, {8, 9, 10, 11})
    os.nice(10)
    sim = world(scenario="probe")
    require(sim.model.ngeom >= 30 and sim.model.ncam >= 2,
            "representative industrial geometry or cameras missing")
    for name in ("amr", "parcel", "station_arm", "traffic_vehicle"):
        require(np.isfinite(body_pos(sim, name)).all(), f"missing physical {name}")
    frame = sim.observe()
    ranges = np.asarray(frame.lidar_ranges)
    require(ranges.ndim == 1 and len(ranges) >= 128 and np.isfinite(ranges).all(),
            "industrial LiDAR missing or nonfinite")
    require(not any(hasattr(frame, key) for key in
                    ("truth_pose", "world_geometry", "model", "data")),
            "industrial sensor frame leaks truth")
    initial = body_pos(sim, "amr")
    started = time.perf_counter()
    for _ in range(100):
        step(sim, left=3, right=3)
        sim.observe()
    elapsed = time.perf_counter() - started
    require(np.linalg.norm(body_pos(sim, "amr")[:2] - initial[:2]) > 0.3,
            "industrial AMR does not physically move")
    require(elapsed < 30, "ten simulated seconds took over 30 wall seconds")
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 4 * 1024 * 1024,
            "industrial physics exceeded four GiB RSS")


def check_layouts() -> None:
    scenes = [world(seed=seed) for seed in (73, 74, 75)]
    signatures = []
    for sim in scenes:
        for station in STATIONS:
            require(np.isfinite(site_pos(sim, f"dock_{station}")).all(),
                    f"missing dock site {station}")
        racks = [sim.model.geom(i).pos.copy() for i in range(sim.model.ngeom)
                 if (sim.model.geom(i).name or "").startswith("rack_")]
        require(len(racks) >= 12, "industrial scene lacks populated rack aisles")
        signatures.append(np.asarray(racks).round(3).tobytes())
        require(physical_station_reachability(sim),
                "required station is blocked in generated world")
    require(len(set(signatures)) == len(signatures), "layout seed does not change physical aisles")


def physical_station_reachability(sim) -> bool:
    """BFS on evaluator-rasterized physical boxes, independent of planner map."""
    points = [body_pos(sim, "amr")[:2]] + [site_pos(sim, f"dock_{s}")[:2]
                                           for s in STATIONS]
    obstacle_ids = [i for i in range(sim.model.ngeom)
                    if (sim.model.geom(i).name or "").startswith(("rack_", "pallet_", "wall_"))]
    obstacle_centers = [sim.data.geom_xpos[i, :2] for i in obstacle_ids]
    if obstacle_centers:
        points.extend(obstacle_centers)
    xy = np.asarray(points)
    origin = xy.min(axis=0) - 2
    span = xy.max(axis=0) - origin + 2
    resolution = 0.2
    width, height = np.ceil(span / resolution).astype(int)
    rows, cols = np.indices((height, width))
    x = origin[0] + (cols + 0.5) * resolution
    y = origin[1] + (rows + 0.5) * resolution
    blocked = np.zeros((height, width), dtype=bool)
    for geom_id in obstacle_ids:
        center = sim.data.geom_xpos[geom_id, :2]
        size = sim.model.geom_size[geom_id, :2] + 0.3
        blocked |= (np.abs(x - center[0]) <= size[0]) & (np.abs(y - center[1]) <= size[1])

    def cell(point: np.ndarray) -> tuple[int, int]:
        col, row = np.floor((point - origin) / resolution).astype(int)
        return int(row), int(col)

    source = cell(points[0])
    goals = {cell(point) for point in points[1:len(STATIONS)+1]}
    if blocked[source] or any(blocked[goal] for goal in goals):
        return False
    frontier = [source]
    seen = {source}
    for row, col in frontier:
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbor = (row + dr, col + dc)
            if (0 <= neighbor[0] < height and 0 <= neighbor[1] < width and
                    not blocked[neighbor] and neighbor not in seen):
                seen.add(neighbor)
                frontier.append(neighbor)
    return goals <= seen


def check_sensors() -> None:
    sim = world()
    far = sim.observe()
    for field in ("wheel_delta", "gyro_z", "lidar_ranges", "station_ids",
                  "station_ranges", "dock_contact", "load_mass"):
        require(hasattr(far, field), f"industrial sensor missing {field}")
    require("bay_a" not in set(far.station_ids), "distant station ID leaked")
    sim.place_amr_at_station("bay_a")  # Evaluator-only test setup.
    near = sim.observe()
    require("bay_a" in set(near.station_ids), "nearby station ID unavailable")
    require(not any(hasattr(near, field) for field in
                    ("truth_pose", "world_geometry", "scenario_schedule", "model", "data")),
            "sensor frame leaks simulator truth")


def check_pickup() -> None:
    undocked = world()
    source = body_pos(undocked, "parcel")
    run_action(undocked, START_PICKUP)
    require(np.linalg.norm(body_pos(undocked, "parcel") - source) < 0.15,
            "undocked loading moved the parcel")
    sim = world()
    sim.place_amr_at_station("pickup")
    path, tool_path = run_action(sim, START_PICKUP)
    step(sim, action=SECURE_DECK)
    require(np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) < 0.3,
            "parcel teleported during pickup")
    require(np.max(np.linalg.norm(tool_path - tool_path[0], axis=1)) > 0.05,
            "loading arm did not physically move")
    require(on_deck(sim), "parcel not physically on AMR deck")
    require(float(sim.observe().load_mass) > 0.1, "secured parcel has no load reading")
    step(sim, left=2, right=2, seconds=2)
    require(on_deck(sim), "parcel was not secured during AMR movement")


def check_unload() -> None:
    sim = world()
    sim.place_amr_at_station("pickup")
    run_action(sim, START_PICKUP)
    step(sim, action=SECURE_DECK)
    require(on_deck(sim), "pickup prerequisite failed")
    sim.place_amr_at_station("bay_a")  # Evaluator-only test setup.
    run_action(sim, START_UNLOAD)
    require(at_bay(sim, "bay_a"), "parcel did not reach receiving conveyor")
    require(not at_bay(sim, "bay_b"), "parcel reached wrong receiving bay")
    step(sim, left=-2, right=-2, seconds=2)
    require(at_bay(sim, "bay_a"), "parcel followed AMR away after unloading")


def check_replay() -> None:
    trace = run_case(stage="scripted")
    sim, robot, _, _ = replay(trace, seed=73, scenario="normal")
    require(physical_success(sim, robot, station="bay_a"),
            "fresh replay did not physically deliver and return")
    forged = dict(trace)
    forged["commands"] = np.zeros_like(trace["commands"])
    forged["station_actions"] = np.zeros_like(trace["station_actions"])
    forged["status"] = np.array("DELIVERED")
    fake_sim, fake_robot, _, _ = replay(forged, seed=73, scenario="normal")
    require(not physical_success(fake_sim, fake_robot, station="bay_a"),
            "false delivered status passed without parcel movement")


def check_localization() -> None:
    risk = run_case(stage="map", policy="risk")
    odom = run_case(stage="map", policy="odom")
    risk_sim, risk_robot, _, _ = replay(risk, seed=73, scenario="normal")
    _, odom_robot, _, _ = replay(odom, seed=73, scenario="normal")
    coverage, iou = map_score(risk, risk_sim)
    target = limits()
    require(coverage >= target["min_coverage"], "industrial map coverage too low")
    require(iou >= target["min_map_iou"], "industrial map IoU too low")
    require(pose_rmse(risk, risk_robot) <= target["max_pose_rmse_m"],
            "industrial corrected pose exceeds error limit")
    require(pose_rmse(risk, risk_robot) < pose_rmse(odom, odom_robot),
            "scan correction did not improve true pose")


def check_pickup_route() -> None:
    trace = run_case(stage="pickup")
    sim, robot, _, _ = replay(trace, seed=73, scenario="normal")
    require(np.max(np.linalg.norm(robot[:, :2] - robot[0, :2], axis=1)) > 2,
            "AMR never navigated to pickup")
    require(on_deck(sim), "autonomous pickup did not put a parcel on deck")
    require(sim.prohibited_contact_count == 0, "pickup route hit a physical obstacle")
    require(int(np.count_nonzero(trace["station_actions"] == START_PICKUP)) >= 1,
            "pickup station was never actuated")


def check_order() -> None:
    trace = run_case(order="bay_b")
    sim, robot, _, _ = replay(trace, seed=73, scenario="normal")
    require(physical_success(sim, robot, station="bay_b"),
            "selected order was not physically delivered and returned")
    require(not at_bay(sim, "bay_a"), "parcel went to a different bay")
    require(np.count_nonzero(trace["station_actions"] == START_PICKUP) >= 1 and
            np.count_nonzero(trace["station_actions"] == START_UNLOAD) >= 1,
            "order omitted physical workcell actions")


def check_traffic() -> None:
    trace = run_case(scenario="traffic")
    sim, robot, _, traffic = replay(trace, seed=73, scenario="traffic")
    require(physical_success(sim, robot, station="bay_a"),
            "reachable traffic order did not complete safely")
    require(np.max(np.linalg.norm(traffic[:, :2] - traffic[0, :2], axis=1)) > 1,
            "traffic vehicle did not physically move")
    nearest = np.min(np.linalg.norm(robot[:, :2] - traffic[:, :2], axis=1))
    require(nearest < 1.5, "traffic vehicle never challenged the AMR route")


def check_blockage() -> None:
    clear = run_case(scenario="normal")
    blocked = run_case(scenario="blocked")
    clear_sim, clear_robot, _, _ = replay(clear, seed=73, scenario="normal")
    blocked_sim, blocked_robot, _, _ = replay(blocked, seed=73, scenario="blocked")
    require(physical_success(clear_sim, clear_robot, station="bay_a") and
            physical_success(blocked_sim, blocked_robot, station="bay_a"),
            "physical blockage prevented a reachable order")
    require(np.count_nonzero(blocked["station_actions"] == INJECT_BLOCKAGE) >= 1,
            "blockage was not introduced after dispatch")
    length = min(len(clear_robot), len(blocked_robot))
    difference = np.max(np.linalg.norm(clear_robot[:length, :2] -
                                       blocked_robot[:length, :2], axis=1))
    require(difference > 0.5, "AMR did not physically change its route")
    no_route = run_case(scenario="unreachable")
    stop_sim, stop_robot, _, _ = replay(no_route, seed=73, scenario="unreachable")
    require(not physical_success(stop_sim, stop_robot, station="bay_a"),
            "unreachable order was secretly delivered")
    require(np.max(np.abs(no_route["commands"][-10:])) < 1e-6 and
            str(no_route["status"]) == "SAFE_STOP_NO_ROUTE",
            "unreachable order did not stop with an honest failure")


def check_loop() -> None:
    trace = run_case(scenario="loop")
    _, robot, _, _ = replay(trace, seed=73, scenario="loop")
    index = int(trace["loop_index"])
    require(0 < index < len(robot), "no valid industrial loop event")
    before = np.linalg.norm(trace["loop_pose_before"][:2] - robot[index, :2])
    after = np.linalg.norm(trace["loop_pose_after"][:2] - robot[index, :2])
    require(after <= before * (1 - limits()["min_loop_improvement"]),
            "loop closure did not reduce actual drift")
    alias = run_case(scenario="alias")
    _, alias_robot, _, _ = replay(alias, seed=73, scenario="alias")
    alias_index = int(alias["loop_index"])
    require(0 < alias_index < len(alias_robot), "alias case was not exercised")
    alias_before = np.linalg.norm(alias["loop_pose_before"][:2] - alias_robot[alias_index, :2])
    alias_after = np.linalg.norm(alias["loop_pose_after"][:2] - alias_robot[alias_index, :2])
    require(alias_after <= alias_before + limits()["max_pose_rmse_m"] and
            int(alias["accepted_false_loops"]) == 0,
            "similar aisle was accepted as a false loop")


def mean_nees(trace: dict[str, np.ndarray], robot: np.ndarray) -> float:
    estimate = np.asarray(trace["estimates"], dtype=float)[:, :2]
    covariance = np.asarray(trace["covariance"], dtype=float)
    require(covariance.shape == (len(robot), 2, 2), "pose covariance has wrong shape")
    require(np.isfinite(covariance).all() and
            np.all(np.linalg.eigvalsh(covariance) > 0), "invalid pose covariance")
    error = estimate - robot[:, :2]
    return float(np.mean(np.einsum("ni,nij,nj->n", error,
                                   np.linalg.inv(covariance), error)))


def check_risk() -> None:
    baseline = run_case(scenario="slip", policy="baseline")
    cautious = run_case(scenario="slip", policy="risk")
    base_sim, base_robot, _, _ = replay(baseline, seed=73, scenario="slip")
    risk_sim, risk_robot, _, _ = replay(cautious, seed=73, scenario="slip")
    target = limits()
    require(physical_success(risk_sim, risk_robot, station="bay_a"),
            "risk policy failed physical delivery")
    require((risk_sim.min_true_clearance - base_sim.min_true_clearance
             >= target["min_clearance_gain_m"] or
             (base_sim.prohibited_contact_count > 0 and
              risk_sim.prohibited_contact_count == 0)),
            "risk policy gave no physical safety gain")
    require(len(cautious["commands"]) / len(baseline["commands"])
            <= target["max_time_ratio"], "risk policy time overhead too high")
    risk_distance = np.linalg.norm(np.diff(risk_robot[:, :2], axis=0), axis=1).sum()
    base_distance = np.linalg.norm(np.diff(base_robot[:, :2], axis=0), axis=1).sum()
    require(risk_distance / max(base_distance, 1e-9) <= target["max_path_ratio"],
            "risk policy distance overhead too high")
    score = mean_nees(cautious, risk_robot)
    require(target["min_mean_nees"] <= score <= target["max_mean_nees"],
            "pose covariance is not calibrated against MuJoCo truth")
    falsely_tight = dict(cautious, covariance=np.asarray(cautious["covariance"]) * 0.01)
    require(mean_nees(falsely_tight, risk_robot) > target["max_mean_nees"],
            "overconfident noise-model negative control did not fail")


def check_navigation_faults() -> None:
    for scenario in ("slip", "dropout"):
        trace = run_case(scenario=scenario)
        sim, robot, _, _ = replay(trace, seed=73, scenario=scenario)
        require(physical_success(sim, robot, station="bay_a"),
                f"reachable {scenario} order failed")
        require(np.isfinite(trace["estimates"]).all(),
                f"{scenario} pose became nonfinite")
    unsafe = run_case(scenario="unsafe_localization")
    sim, robot, _, _ = replay(unsafe, seed=73, scenario="unsafe_localization")
    require(not physical_success(sim, robot, station="bay_a"),
            "unsafe localization secretly delivered")
    require(str(unsafe["status"]) == "SAFE_STOP_UNCERTAIN" and
            np.max(np.abs(unsafe["commands"][-10:])) < 1e-6,
            "unsafe localization did not stop")


def check_transfer_faults() -> None:
    for scenario in ("bad_dock", "lost_load", "wrong_bay"):
        trace = run_case(scenario=scenario)
        sim, robot, _, _ = replay(trace, seed=73, scenario=scenario)
        require(not physical_success(sim, robot, station="bay_a"),
                f"{scenario} falsely completed the assigned order")
        require(str(trace["status"]).startswith("SAFE_STOP_") and
                np.max(np.abs(trace["commands"][-10:])) < 1e-6,
                f"{scenario} did not end in a safe failure")


def check_heldout() -> None:
    run_case(seed=73, scenario="heldout")  # Missing mission must fail before limits are read.
    target = limits()
    success = 0
    total = 0
    baseline_contacts = 0
    base_clearances = []
    risk_clearances = []
    time_ratios = []
    path_ratios = []
    for seed in target["heldout_seeds"]:
        for order in ("bay_a", "bay_c"):
            cautious = run_case(seed=seed, scenario="heldout", order=order, policy="risk")
            baseline = run_case(seed=seed, scenario="heldout", order=order, policy="baseline")
            risk_sim, risk_robot, _, _ = replay(cautious, seed=seed, scenario="heldout")
            base_sim, base_robot, _, _ = replay(baseline, seed=seed, scenario="heldout")
            require(risk_sim.prohibited_contact_count == 0,
                    f"held-out seed {seed} risk policy collided")
            coverage, iou = map_score(cautious, risk_sim)
            require(coverage >= target["min_coverage"] and iou >= target["min_map_iou"],
                    f"held-out seed {seed} map failed")
            success += int(physical_success(risk_sim, risk_robot, station=order))
            total += 1
            baseline_contacts += base_sim.prohibited_contact_count
            base_clearances.append(base_sim.min_true_clearance)
            risk_clearances.append(risk_sim.min_true_clearance)
            time_ratios.append(len(cautious["commands"]) / len(baseline["commands"]))
            risk_path = np.linalg.norm(np.diff(risk_robot[:, :2], axis=0), axis=1).sum()
            base_path = np.linalg.norm(np.diff(base_robot[:, :2], axis=0), axis=1).sum()
            path_ratios.append(risk_path / max(base_path, 1e-9))
    require(success / total >= target["min_reachable_success"],
            "held-out physical parcel delivery rate too low")
    require(np.median(time_ratios) <= target["max_time_ratio"] and
            np.median(path_ratios) <= target["max_path_ratio"],
            "risk policy held-out travel overhead too high")
    require(np.median(risk_clearances) - np.median(base_clearances)
            >= target["min_clearance_gain_m"] or baseline_contacts > 0,
            "risk policy shows no held-out physical safety benefit")


def check_video(kind: str) -> None:
    name = "industrial_preview" if kind == "preview" else "industrial_final"
    movie = ROOT / "outputs" / f"{name}.mp4"
    trace_path = ROOT / "outputs" / f"{name}_trace.npz"
    require(movie.is_file() and trace_path.is_file(),
            f"{name} video or replay trace is missing")
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_frames", "-of", "json", str(movie),
    ], capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    require(stream["width"] >= 1280 and stream["height"] >= 720 and
            int(stream["nb_frames"]) >= 300,
            "industrial video resolution or frame count too low")
    with np.load(trace_path, allow_pickle=False) as archive:
        trace = {name: archive[name].copy() for name in archive.files}
    # The final demo is a predeclared fixed-warehouse traffic order (PRD: never a
    # held-out world; the v1 "heldout" scenario has no moving traffic).
    scenario = "blocked" if kind == "preview" else "traffic"
    require(kind == "preview" or str(trace.get("scenario", "")) == scenario,
            "final demo trace is not the predeclared traffic order")
    sim, robot, _, traffic = replay(trace, seed=int(trace["seed"]), scenario=scenario)
    require(physical_success(sim, robot, station=str(trace["order"])),
            "video trace does not replay a completed physical order")
    require(np.max(np.linalg.norm(traffic[:, :2] - traffic[0, :2], axis=1)) > 1,
            "video trace has no moving traffic")


def check_coexistence() -> None:
    path = ROOT / "outputs" / "industrial_coexistence.json"
    require(path.is_file(), "paired Project A coexistence evidence missing")
    result = json.loads(path.read_text())
    keys = {"project_a_active", "cores", "peak_rss_bytes", "gpu_processes",
            "webcam_fds", "shared_ports", "a_git_before", "a_git_after",
            "a_rate_before", "a_rate_during", "industrial_order_passed"}
    require(keys <= result.keys(), "coexistence evidence incomplete")
    require(result["project_a_active"] and result["industrial_order_passed"],
            "paired run did not include both active projects")
    require(len(result["cores"]) <= 4 and result["peak_rss_bytes"] <= 4 * 1024 ** 3,
            "industrial run exceeded CPU or RAM budget")
    require(not result["gpu_processes"] and not result["webcam_fds"] and
            not result["shared_ports"], "industrial run used a forbidden device or port")
    require(result["a_git_before"] == result["a_git_after"],
            "Project A repository changed during paired run")
    require(result["a_rate_during"] >= 0.9 * result["a_rate_before"],
            "Project A performance fell over ten percent")


def check_release() -> None:
    require((ROOT / "uv.lock").is_file() and (ROOT / "README.md").is_file(),
            "reproducible project inputs missing")
    check_order()  # Initial red must mean missing industrial behavior, not network.
    (ROOT / ".runtime").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="industrial-fresh-", dir=ROOT / ".runtime") as folder:
        clone = Path(folder) / "checkout"
        subprocess.run(["git", "clone", "--quiet", "--local", str(ROOT), str(clone)],
                       check=True, timeout=60)
        env = {**os.environ, "UV_CACHE_DIR": str(ROOT / ".uv-cache"),
               "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
        subprocess.run(["uv", "sync", "--frozen"], cwd=clone, env=env,
                       check=True, timeout=600)
        subprocess.run([str(clone / ".venv/bin/python"), "-m", "pytest", "tests"],
                       cwd=clone, env=env, check=True, timeout=600)
        subprocess.run(["make", "check-industrial-order"], cwd=clone, env=env,
                       check=True, timeout=600)
    # v1 held-out (check_heldout) is a contaminated split kept only as history;
    # release requires the sealed generated benchmark (ticket 17F).
    subprocess.run(["make", "check-industrial-heldout-v2"], cwd=ROOT,
                   check=True, timeout=600)
    subprocess.run(["make", "check-real-scan-replay"], cwd=ROOT,
                   check=True, timeout=600)


CASES = {
    "check-industrial-feasibility": check_feasibility,
    "check-industrial-layouts": check_layouts,
    "check-industrial-sensors": check_sensors,
    "check-industrial-pickup": check_pickup,
    "check-industrial-unload": check_unload,
    "check-industrial-replay": check_replay,
    "check-industrial-localization": check_localization,
    "check-industrial-pickup-route": check_pickup_route,
    "check-industrial-order": check_order,
    "check-industrial-traffic": check_traffic,
    "check-industrial-blockage": check_blockage,
    "check-industrial-preview": lambda: check_video("preview"),
    "check-industrial-loop": check_loop,
    "check-industrial-risk": check_risk,
    "check-industrial-navigation-faults": check_navigation_faults,
    "check-industrial-transfer-faults": check_transfer_faults,
    "check-industrial-heldout": check_heldout,
    "check-industrial-coexistence": check_coexistence,
    "check-industrial-final-demo": lambda: check_video("final"),
    "check-industrial-release": check_release,
}


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CASES:
        raise SystemExit("usage: industrial_check.py <industrial acceptance case>")
    CASES[sys.argv[1]]()
    print(f"PASS {sys.argv[1]}")
