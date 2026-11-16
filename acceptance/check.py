"""Frozen, external checks for the warehouse-courier public mission seam.

Mission artifacts contain commands and estimates, never simulator ground truth.
This checker reconstructs physical outcomes by replaying wheel commands in a
fresh MuJoCo world and reading that world's state and contacts.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import resource
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LIMITS = ROOT / "acceptance" / "thresholds.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def limits() -> dict:
    result = json.loads(LIMITS.read_text())
    required = {"min_coverage", "min_map_iou", "max_pose_rmse_m",
                "min_loop_improvement", "min_clearance_gain_m",
                "min_reachable_success", "heldout_seeds", "goal_tolerance_m",
                "max_time_ratio", "max_path_ratio"}
    require(required <= result.keys(), "threshold register is incomplete")
    return result


def run_case(*, seed: int = 73, variant: str = "simple", policy: str = "risk",
             stage: str = "full") -> dict[str, np.ndarray]:
    (ROOT / ".runtime").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="courier-accept-", dir=ROOT / ".runtime") as folder:
        output = Path(folder) / "trace.npz"
        command = [sys.executable, "-m", "mobile_fusion.mission", "--seed", str(seed),
                   "--variant", variant, "--policy", policy, "--stage", stage,
                   "--output", str(output)]
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)
        require(run.returncode == 0, f"mission command failed ({run.returncode}): {run.stderr[-1200:]}")
        require(output.is_file(), "mission wrote no trace artifact")
        with np.load(output, allow_pickle=False) as archive:
            require("truth" not in archive.files and "world_geometry" not in archive.files,
                    "navigation trace contains hidden simulator state")
            return {name: archive[name].copy() for name in archive.files}


def replay(trace: dict, *, seed: int, variant: str) -> tuple[np.ndarray, int, float, object]:
    from mobile_fusion.warehouse import WarehouseWorld

    world = WarehouseWorld(seed=seed, variant=variant)
    commands = np.asarray(trace["commands"])
    require(commands.ndim == 2 and commands.shape[1] == 2 and len(commands) > 0,
            "trace has no finite wheel-command sequence")
    require(np.isfinite(commands).all(), "non-finite wheel command")
    dt = float(trace["dt"])
    require(0 < dt <= 0.2, "invalid command sample interval")
    poses = [world.data.qpos[:3].copy()]
    min_clearance = math.inf
    for left, right in commands:
        world.drive(left=float(left), right=float(right), seconds=dt)
        poses.append(world.data.qpos[:3].copy())
        min_clearance = min(min_clearance, float(world.true_clearance()))
    return np.asarray(poses), int(world.obstacle_contact_count), min_clearance, world


def pose_rmse(estimated: np.ndarray, truth: np.ndarray) -> float:
    require(estimated.shape == truth.shape, "estimate and replay have different lengths")
    return float(np.sqrt(np.mean(np.sum((estimated[:, :2] - truth[:, :2]) ** 2, axis=1))))


def map_score(trace: dict, world: object) -> tuple[float, float]:
    grid = np.asarray(trace["occupancy"])
    require(grid.ndim == 2 and grid.size > 0 and set(np.unique(grid)).issubset({-1, 0, 1}),
            "occupancy grid has invalid shape or values")
    origin = np.asarray(trace["map_origin"], dtype=float)
    resolution = float(trace["map_resolution"])
    actual = world.truth_grid(origin=origin, resolution=resolution, shape=grid.shape)
    known = grid != -1
    occupied = grid == 1
    true_occupied = actual == 1
    union = np.count_nonzero(occupied | true_occupied)
    iou = np.count_nonzero(occupied & true_occupied) / union if union else 0.0
    return float(np.mean(known)), float(iou)


def check_feasibility() -> None:
    from mobile_fusion.warehouse import WarehouseWorld

    world = WarehouseWorld(seed=73, variant="simple")
    frame = world.observe()
    ranges = np.asarray(frame.lidar_ranges)
    require(ranges.ndim == 1 and len(ranges) >= 64, "LiDAR has too few rays")
    require(np.isfinite(ranges).all() and np.count_nonzero(ranges > 0) >= 64,
            "LiDAR rays do not reach physical warehouse geometry")
    require(np.ptp(ranges) > 0.5, "LiDAR rays do not distinguish warehouse geometry")
    require(not hasattr(frame, "truth_pose") and not hasattr(frame, "world_geometry"),
            "sensor frame leaks simulator truth")
    image = np.asarray(world.render_rgb(width=640, height=360))
    require(image.shape == (360, 640, 3) and image.std() > 5,
            "3D renderer did not return a nonblank simulation frame")
    initial = world.data.qpos[:2].copy()
    started = time.perf_counter()
    world.drive(left=3, right=3, seconds=10)
    require(np.linalg.norm(world.data.qpos[:2] - initial) > 0.2,
            "physical rover did not move")
    require(time.perf_counter() - started < 30, "headless physics is too slow")
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 4 * 1024 * 1024,
            "feasibility spike exceeded four GiB RSS")
    require(world.model.ngeom > 10, "warehouse lacks physical obstacle geometry")
    probe = WarehouseWorld(seed=73, variant="collision_probe")
    probe.drive(left=3, right=3, seconds=5)
    require(probe.obstacle_contact_count > 0,
            "rover passed through a physical obstacle without a MuJoCo contact")


def check_sensor_world() -> None:
    trace = run_case(stage="sensor")
    truth, _, _, _ = replay(trace, seed=73, variant="simple")
    require(np.linalg.norm(truth[-1, :2] - truth[0, :2]) > 0.2,
            "commands do not move the physical rover")
    require(np.asarray(trace["estimates"]).shape == truth.shape,
            "sensor-only navigator produced no aligned pose sequence")


def check_lidar_map() -> None:
    trace = run_case(stage="map")
    _, _, _, world = replay(trace, seed=73, variant="simple")
    coverage, iou = map_score(trace, world)
    target = limits()
    require(coverage >= target["min_coverage"], f"map coverage {coverage:.3f} is too low")
    require(iou >= target["min_map_iou"], f"map IoU {iou:.3f} is too low")


def check_scan_localization() -> None:
    scan = run_case(stage="map", policy="risk")
    odom = run_case(stage="map", policy="odom")
    truth, _, _, _ = replay(scan, seed=73, variant="simple")
    odom_truth, _, _, _ = replay(odom, seed=73, variant="simple")
    require(pose_rmse(scan["estimates"], truth) < pose_rmse(odom["estimates"], odom_truth),
            "scan correction did not improve MuJoCo pose error")
    require(pose_rmse(scan["estimates"], truth) <= limits()["max_pose_rmse_m"],
            "scan-corrected pose error exceeds frozen limit")


def check_exploration() -> None:
    trace = run_case(stage="explore")
    truth, contacts, _, world = replay(trace, seed=73, variant="simple")
    coverage, _ = map_score(trace, world)
    require(contacts == 0, "exploration collided with a warehouse obstacle")
    require(coverage >= limits()["min_coverage"], "frontier exploration left too much unseen")
    require(np.linalg.norm(truth[-1, :2] - truth[0, :2]) <= limits()["goal_tolerance_m"],
            "explorer did not return to the depot")


def check_delivery() -> None:
    trace = run_case(stage="full", policy="baseline")
    truth, contacts, _, world = replay(trace, seed=73, variant="simple")
    require(contacts == 0, "delivery collided with a warehouse obstacle")
    require(np.min(np.linalg.norm(truth[:, :2] - world.delivery_goal, axis=1))
            <= limits()["goal_tolerance_m"], "physical rover never reached the selected goal")


def check_loop_closure() -> None:
    trace = run_case(stage="full", variant="loop")
    truth, _, _, _ = replay(trace, seed=73, variant="loop")
    index = int(trace["loop_index"])
    require(0 < index < len(truth), "no valid return-loop event")
    before = float(np.linalg.norm(trace["loop_pose_before"][:2] - truth[index, :2]))
    after = float(np.linalg.norm(trace["loop_pose_after"][:2] - truth[index, :2]))
    require(after <= before * (1 - limits()["min_loop_improvement"]),
            "accepted loop did not reduce actual pose drift")
    alias = run_case(stage="full", variant="alias")
    alias_truth, _, _, _ = replay(alias, seed=73, variant="alias")
    alias_index = int(alias["loop_index"])
    require(0 < alias_index < len(alias_truth), "false-loop scenario was not exercised")
    alias_before = float(np.linalg.norm(alias["loop_pose_before"][:2] - alias_truth[alias_index, :2]))
    alias_after = float(np.linalg.norm(alias["loop_pose_after"][:2] - alias_truth[alias_index, :2]))
    require(alias_after <= alias_before + limits()["max_pose_rmse_m"],
            "misleading loop caused a physically wrong pose jump")
    require(int(alias["accepted_false_loops"]) == 0, "misleading loop candidate was accepted")


def check_risk_policy() -> None:
    baseline = run_case(variant="slip", policy="baseline")
    cautious = run_case(variant="slip", policy="risk")
    _, base_contacts, base_clearance, _ = replay(baseline, seed=73, variant="slip")
    _, risk_contacts, risk_clearance, _ = replay(cautious, seed=73, variant="slip")
    require(risk_contacts == 0, "risk-aware policy collided")
    require(risk_clearance - base_clearance >= limits()["min_clearance_gain_m"]
            or (base_contacts > 0 and risk_contacts == 0),
            "uncertainty-aware policy produced no physical safety improvement")


def check_recovery() -> None:
    blocked = run_case(variant="blocked")
    truth, contacts, _, world = replay(blocked, seed=73, variant="blocked")
    require(contacts == 0, "late blockage caused collision")
    require(np.min(np.linalg.norm(truth[:, :2] - world.delivery_goal, axis=1))
            <= limits()["goal_tolerance_m"], "rover did not detour to the goal")
    no_route = run_case(variant="unreachable")
    truth, contacts, _, world = replay(no_route, seed=73, variant="unreachable")
    require(contacts == 0, "unreachable case caused collision")
    require(np.min(np.linalg.norm(truth[:, :2] - world.delivery_goal, axis=1))
            > limits()["goal_tolerance_m"], "unreachable goal was secretly reached")
    require(str(no_route["status"]) == "SAFE_STOP_NO_ROUTE", "no-route result was a false success")
    require(np.max(np.abs(no_route["commands"][-10:])) < 1e-6, "rover did not stop")


def check_disturbances() -> None:
    for variant in ("slip", "dropout"):
        trace = run_case(variant=variant)
        truth, contacts, _, _ = replay(trace, seed=73, variant=variant)
        require(contacts == 0, f"{variant} run collided")
        require(np.isfinite(trace["estimates"]).all(), f"{variant} estimate became non-finite")
        require(np.isfinite(truth).all(), f"{variant} physics became non-finite")


def check_heldout() -> None:
    # Exercise the mission seam before reading the T0 threshold register, so
    # the base-code red means missing mission behavior rather than missing data.
    run_case(seed=73, variant="heldout")
    target = limits()
    successes = 0
    baseline_collisions = 0
    risk_clearances = []
    baseline_clearances = []
    time_ratios = []
    path_ratios = []
    for seed in target["heldout_seeds"]:
        trace = run_case(seed=seed, variant="heldout")
        truth, contacts, risk_clearance, world = replay(trace, seed=seed, variant="heldout")
        baseline = run_case(seed=seed, variant="heldout", policy="baseline")
        base_truth, base_contacts, base_clearance, _ = replay(
            baseline, seed=seed, variant="heldout")
        require(contacts == 0, f"held-out seed {seed} collided")
        baseline_collisions += base_contacts
        risk_clearances.append(risk_clearance)
        baseline_clearances.append(base_clearance)
        time_ratios.append(len(trace["commands"]) / len(baseline["commands"]))
        risk_distance = float(np.linalg.norm(np.diff(truth[:, :2], axis=0), axis=1).sum())
        base_distance = float(np.linalg.norm(np.diff(base_truth[:, :2], axis=0), axis=1).sum())
        path_ratios.append(risk_distance / max(base_distance, 1e-9))
        reached_goal = (np.min(np.linalg.norm(truth[:, :2] - world.delivery_goal, axis=1))
                        <= target["goal_tolerance_m"])
        returned = (np.linalg.norm(truth[-1, :2] - truth[0, :2])
                    <= target["goal_tolerance_m"])
        successes += int(reached_goal and returned)
        coverage, iou = map_score(trace, world)
        require(coverage >= target["min_coverage"] and iou >= target["min_map_iou"],
                f"held-out seed {seed} map failed")
    require(successes / len(target["heldout_seeds"]) >= target["min_reachable_success"],
            "held-out delivery rate below frozen limit")
    require(np.median(time_ratios) <= target["max_time_ratio"],
            "risk-aware policy takes too much extra time")
    require(np.median(path_ratios) <= target["max_path_ratio"],
            "risk-aware policy takes too much extra distance")
    require(np.median(risk_clearances) - np.median(baseline_clearances)
            >= target["min_clearance_gain_m"] or baseline_collisions > 0,
            "held-out risk policy shows no physical clearance or collision benefit")


def check_real_scan_replay() -> None:
    from mobile_fusion.radish import replay_carmen

    source = ROOT / "data" / "intel_raw.carmen"
    require(source.is_file(), "attributed Intel raw laser log missing from project-local data")
    report = replay_carmen(source)
    actual_scans = sum(line.startswith("FLASER ") for line in source.read_text().splitlines())
    occupied_cells = np.count_nonzero(np.asarray(report.occupancy) == 1)
    require(actual_scans > 100 and report.scan_count == actual_scans and occupied_cells > 100,
            "real laser log produced no meaningful scan map")


def check_video(name: str) -> None:
    output = ROOT / "outputs" / ("courier_preview.mp4" if name == "check-demo-preview"
                                  else "courier_final.mp4")
    require(output.is_file(), f"{output.name} was not rendered")
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=width,height,nb_frames", "-show_entries",
               "format=duration", "-of", "json", str(output)]
    probe = subprocess.run(command, capture_output=True, text=True, check=True)
    metadata = json.loads(probe.stdout)
    stream = metadata["streams"][0]
    require(stream["width"] >= 960 and stream["height"] >= 540
            and int(stream["nb_frames"]) >= 300,
            "video resolution or frame count below visual review minimum")


def check_release() -> None:
    require((ROOT / "uv.lock").is_file() and (ROOT / "README.md").is_file(),
            "fresh-run inputs are missing")
    (ROOT / ".runtime").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="courier-fresh-", dir=ROOT / ".runtime") as folder:
        clone = Path(folder) / "checkout"
        subprocess.run(["git", "clone", "--quiet", "--local", str(ROOT), str(clone)],
                       cwd=ROOT, check=True, timeout=60)
        environment = {**os.environ, "UV_CACHE_DIR": str(ROOT / ".uv-cache"),
                       "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
        subprocess.run(["uv", "sync", "--frozen"], cwd=clone, env=environment,
                       check=True, timeout=600)
        subprocess.run([str(clone / ".venv/bin/python"), "-m", "pytest", "tests"],
                       cwd=clone, env=environment, check=True, timeout=600)
    subprocess.run([sys.executable, "-m", "pytest", "tests"], cwd=ROOT, check=True, timeout=600)
    check_heldout()
    check_real_scan_replay()


CASES = {
    "check-feasibility": check_feasibility,
    "check-sensor-world": check_sensor_world,
    "check-lidar-map": check_lidar_map,
    "check-scan-localization": check_scan_localization,
    "check-exploration": check_exploration,
    "check-delivery": check_delivery,
    "check-demo-preview": lambda: check_video("check-demo-preview"),
    "check-loop-closure": check_loop_closure,
    "check-risk-policy": check_risk_policy,
    "check-recovery": check_recovery,
    "check-disturbances": check_disturbances,
    "check-heldout": check_heldout,
    "check-real-scan-replay": check_real_scan_replay,
    "check-final-demo": lambda: check_video("check-final-demo"),
    "check-release": check_release,
}


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CASES:
        raise SystemExit("usage: check.py <approved check case>")
    CASES[sys.argv[1]]()
    print(f"PASS {sys.argv[1]}")
