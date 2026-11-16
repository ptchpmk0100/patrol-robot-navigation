"""Frozen public-seam checks for generated warehouse benchmark v2."""

from __future__ import annotations

from collections import deque
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
GUARDRAILS = json.loads((ROOT / "acceptance" / "generated_guardrails.json").read_text())
FAMILIES = ("parallel", "cross", "islands")
ORDERS = ("bay_a", "bay_c")
POLICIES = ("baseline", "risk")
FORBIDDEN_TRACE_KEYS = {
    "truth", "truth_pose", "world_geometry", "parcel_truth", "scenario_schedule",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def generated_api():
    try:
        from mobile_fusion.industrial.generated import (
            FAMILIES as implemented_families,
            GeneratedIndustrialWorld,
            generate_world,
            validate_world,
        )
    except ImportError as error:
        raise AssertionError("generated warehouse API is missing") from error
    require(tuple(implemented_families) == FAMILIES,
            "generated warehouse topology families differ from the frozen contract")
    return GeneratedIndustrialWorld, generate_world, validate_world


def spec_payload(spec) -> dict:
    require(callable(getattr(spec, "to_dict", None)), "world spec has no public to_dict")
    value = spec.to_dict()
    require(isinstance(value, dict), "world spec did not serialize to an object")
    required = {"version", "seed", "family", "bounds", "obstacles", "stations"}
    require(required <= value.keys(), "world spec schema is incomplete")
    require(value["version"] == GUARDRAILS["generator_version"],
            "world spec generator version changed")
    require(value["family"] in FAMILIES, "world spec has unknown topology family")
    bounds = np.asarray(value["bounds"], dtype=float)
    require(bounds.shape == (4,) and np.isfinite(bounds).all() and
            bounds[0] < bounds[2] and bounds[1] < bounds[3], "invalid world bounds")
    stations = value["stations"]
    require(isinstance(stations, dict) and
            {"depot", "pickup", "bay_a", "bay_c"} <= stations.keys(),
            "world spec station graph is incomplete")
    for point in stations.values():
        require(np.asarray(point, dtype=float).shape == (2,), "invalid station coordinate")
    for obstacle in value["obstacles"]:
        require(isinstance(obstacle, dict) and {"id", "bounds"} <= obstacle.keys(),
                "invalid obstacle record")
        rectangle = np.asarray(obstacle["bounds"], dtype=float)
        require(rectangle.shape == (4,) and rectangle[0] < rectangle[2] and
                rectangle[1] < rectangle[3], "invalid obstacle bounds")
    return value


def independent_connectivity(payload: dict, *, radius: float = 0.43,
                             clearance: float = 0.05,
                             resolution: float = 0.10) -> bool:
    xmin, ymin, xmax, ymax = map(float, payload["bounds"])
    width = math.ceil((xmax - xmin) / resolution)
    height = math.ceil((ymax - ymin) / resolution)
    yy, xx = np.indices((height, width))
    x = xmin + (xx + 0.5) * resolution
    y = ymin + (yy + 0.5) * resolution
    margin = radius + clearance
    blocked = ((x < xmin + margin) | (x > xmax - margin) |
               (y < ymin + margin) | (y > ymax - margin))
    for obstacle in payload["obstacles"]:
        left, bottom, right, top = map(float, obstacle["bounds"])
        blocked |= ((x >= left - margin) & (x <= right + margin) &
                    (y >= bottom - margin) & (y <= top + margin))

    def cell(point) -> tuple[int, int]:
        px, py = map(float, point)
        return int((py - ymin) // resolution), int((px - xmin) // resolution)

    targets = [cell(payload["stations"][name]) for name in
               ("depot", "pickup", "bay_a", "bay_c")]
    if any(not (0 <= row < height and 0 <= col < width) or blocked[row, col]
           for row, col in targets):
        return False
    seen = {targets[0]}
    queue = deque([targets[0]])
    while queue:
        row, col = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor = row + dr, col + dc
            if (0 <= neighbor[0] < height and 0 <= neighbor[1] < width and
                    not blocked[neighbor] and neighbor not in seen):
                seen.add(neighbor)
                queue.append(neighbor)
    return all(target in seen for target in targets)


def check_generator() -> None:
    _, generate_world, validate_world = generated_api()
    identities = set()
    for index, family in enumerate(FAMILIES):
        seed = 6101 + index * 100
        first = generate_world(seed=seed, family=family)
        second = generate_world(seed=seed, family=family)
        first_payload = spec_payload(first)
        second_payload = spec_payload(second)
        encoded = canonical(first_payload)
        require(encoded == canonical(second_payload),
                f"{family} generation is nondeterministic")
        identity = hashlib.sha256(encoded.encode()).hexdigest()
        require(getattr(first, "identity", None) == identity,
                "world identity is not its canonical content hash")
        identities.add(identity)
        require(independent_connectivity(first_payload),
                f"{family} world fails independent footprint connectivity")
        report = validate_world(first, footprint_radius=0.43, clearance=0.05,
                                orders=ORDERS)
        require(bool(getattr(report, "feasible", False)),
                f"validator rejected admitted {family} world")
        require(set(getattr(report, "orders", ())) == set(ORDERS),
                "validator report omits an evaluated order")
    require(len(identities) == len(FAMILIES), "topology families are not structurally distinct")


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def grid_clearance(path: np.ndarray, occupied: np.ndarray, *, resolution: float,
                   origin: np.ndarray) -> float:
    cells = np.argwhere(occupied)
    centers = origin + resolution * np.column_stack((cells[:, 1] + 0.5,
                                                      cells[:, 0] + 0.5))
    return min(float(np.min(np.linalg.norm(centers - point, axis=1)))
               for point in path)


def check_global_planner() -> None:
    try:
        from mobile_fusion.industrial.planning_v2 import plan
    except ImportError as error:
        raise AssertionError("generic v2 global planner is missing") from error
    occupied = np.zeros((60, 80), dtype=bool)
    occupied[:, 38:42] = True
    occupied[17:24, 38:42] = False
    occupied[38:53, 38:42] = False
    origin = np.array([0.0, 0.0])
    resolution = 0.20
    start = np.array([1.0, 5.0])
    goal = np.array([15.0, 5.0])
    arguments = dict(costmap=occupied, origin=origin, resolution=resolution,
                     start=start, goal=goal, covariance=np.eye(2) * 0.05,
                     footprint_radius=0.43)
    baseline = np.asarray(plan(policy="baseline", **arguments), dtype=float)
    risk = np.asarray(plan(policy="risk", **arguments), dtype=float)
    for name, path in (("baseline", baseline), ("risk", risk)):
        require(path.ndim == 2 and path.shape[1] == 2 and len(path) >= 2,
                f"{name} planner returned no coordinate path")
        require(np.linalg.norm(path[0] - start) <= resolution * 2 and
                np.linalg.norm(path[-1] - goal) <= resolution * 2,
                f"{name} path does not join start and goal")
        require(np.isfinite(path).all(), f"{name} path is nonfinite")
    base_clearance = grid_clearance(baseline, occupied, resolution=resolution,
                                    origin=origin)
    risk_clearance = grid_clearance(risk, occupied, resolution=resolution,
                                    origin=origin)
    require(risk_clearance - base_clearance >= 0.20,
            "risk planner did not select the wider corridor")
    require(path_length(risk) / path_length(baseline) <= 1.5,
            "risk planner fixture overhead is excessive")
    repeat = np.asarray(plan(policy="risk", **arguments), dtype=float)
    require(np.array_equal(risk, repeat), "global planner is nondeterministic")


def replay_generated(spec, trace: dict):
    GeneratedIndustrialWorld, _, _ = generated_api()
    require(not FORBIDDEN_TRACE_KEYS.intersection(trace), "mission trace leaked truth")
    commands = np.asarray(trace["commands"], dtype=float)
    actions = np.asarray(trace["station_actions"], dtype=int)
    dt = float(trace["dt"])
    require(commands.ndim == 2 and commands.shape[1] == 2 and len(commands) > 10,
            "generated mission has no command sequence")
    require(actions.shape == (len(commands),), "generated station actions are misaligned")
    world = GeneratedIndustrialWorld(spec)
    robot = [np.asarray(world.data.body("amr").xpos, dtype=float).copy()]
    for command, action in zip(commands, actions, strict=True):
        world.step(left=float(command[0]), right=float(command[1]),
                   station_action=int(action), seconds=dt)
        robot.append(np.asarray(world.data.body("amr").xpos, dtype=float).copy())
    return world, np.asarray(robot)


def physical_success(world, robot: np.ndarray, order: str) -> bool:
    parcel = np.asarray(world.data.body("parcel").xpos, dtype=float)
    destination = np.asarray(world.data.site(f"drop_{order}").xpos, dtype=float)
    depot = np.asarray(world.data.site("dock_depot").xpos, dtype=float)
    return bool(np.linalg.norm(parcel - destination) < 0.4 and
                np.linalg.norm(robot[-1, :2] - depot[:2]) < 0.5 and
                world.prohibited_contact_count == 0)


def check_navigation_stack() -> None:
    try:
        from mobile_fusion.industrial.generated import generate_world
        from mobile_fusion.industrial.generated_mission import run_generated_mission
    except ImportError as error:
        raise AssertionError("generated mission and recovery stack are missing") from error
    spec = generate_world(seed=7301, family="cross")
    trace = run_generated_mission(spec=spec, order="bay_a", policy="risk",
                                  late_blockage=False)
    world, robot = replay_generated(spec, trace)
    require(physical_success(world, robot, "bay_a"),
            "generated development order failed independent physical replay")
    blocked = run_generated_mission(spec=spec, order="bay_a", policy="risk",
                                    late_blockage=True)
    blocked_world, _ = replay_generated(spec, blocked)
    require(str(blocked["status"]).startswith("SAFE_STOP_") and
            np.max(np.abs(np.asarray(blocked["commands"])[-10:])) < 1e-9,
            "bounded recovery did not terminate with a stationary safe stop")
    require(blocked_world.prohibited_contact_count == 0,
            "bounded recovery collided before safe stop")


def validate_report(report: dict, *, expected_cases: int, fresh: bool) -> None:
    required = {"schema_version", "generator_version", "manifest_sha256",
                "source_commit", "fresh", "workers", "gpu_used", "case_count",
                "replay_count", "cases", "failures", "summary", "artifacts",
                "report_id"}
    require(required <= report.keys(), "benchmark report schema is incomplete")
    require(report["generator_version"] == GUARDRAILS["generator_version"],
            "benchmark used a different generator version")
    require(report["fresh"] is fresh, "benchmark fresh/cache mode is incorrect")
    require(1 <= int(report["workers"]) <= GUARDRAILS["max_workers"],
            "benchmark worker count exceeds its budget")
    require(report["gpu_used"] is False, "benchmark used a GPU")
    require(report["case_count"] == expected_cases and
            report["replay_count"] == expected_cases,
            "benchmark matrix or replay count is incomplete")
    cases = report["cases"]
    require(isinstance(cases, list) and len(cases) == expected_cases,
            "benchmark case table is incomplete")
    identities = set()
    for case in cases:
        keys = {"seed", "family", "order", "policy", "trace_sha256",
                "replay_verdict", "failure_category"}
        require(keys <= case.keys(), "benchmark case record is incomplete")
        identity = case["seed"], case["family"], case["order"], case["policy"]
        identities.add(identity)
        require(case["failure_category"] in {
            "none", "generator_rejection", "no_route", "localization_divergence",
            "map_quality", "collision", "transfer", "wrong_bay",
            "depot_return", "stalled", "timeout",
        }, "benchmark failure category is not frozen vocabulary")
    require(len(identities) == expected_cases, "benchmark contains duplicate cases")
    stable = dict(report)
    stable.pop("report_id")
    require(report["report_id"] == hashlib.sha256(canonical(stable).encode()).hexdigest(),
            "benchmark report identity is not content-addressed")


def check_benchmark_smoke() -> None:
    try:
        from mobile_fusion.industrial.benchmark_v2 import run_benchmark
    except ImportError as error:
        raise AssertionError("paired v2 benchmark runner is missing") from error
    entries = [
        {"seed": 8101, "family": "parallel"},
        {"seed": 8201, "family": "islands"},
    ]
    with tempfile.TemporaryDirectory(prefix="generated-benchmark-") as folder:
        output = Path(folder)
        report = run_benchmark(entries=entries, orders=ORDERS, policies=POLICIES,
                               workers=2, fresh=True, output_dir=output)
        validate_report(report, expected_cases=8, fresh=True)
        require((output / "report.json").is_file() and
                (output / "cases.csv").is_file() and
                (output / "report.md").is_file(),
                "benchmark did not write JSON, CSV and Markdown evidence")
        plots = sorted(output.glob("*.svg"))
        require(len(plots) >= 4 and all(path.stat().st_size > 200 for path in plots),
                "benchmark static plots are missing or empty")
        with (output / "cases.csv").open(newline="") as stream:
            require(len(list(csv.DictReader(stream))) == 8,
                    "benchmark CSV does not match its case matrix")


def require_current_source(report: dict) -> None:
    """Evidence must come from a clean tree whose code still matches HEAD."""
    import subprocess

    require(report.get("source_dirty") is False and
            isinstance(report.get("source_commit"), str),
            "benchmark evidence came from an uncommitted or unknown source tree")
    commit = report["source_commit"]
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"],
                              cwd=ROOT, capture_output=True)
    require(ancestor.returncode == 0, "benchmark evidence commit is not in this history")
    changed = subprocess.run(
        ["git", "diff", "--name-only", commit, "HEAD", "--", *RESULT_PATHS],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    require(not changed, "benchmark evidence is stale: code changed since it was produced")


# Code that can change a benchmark result. Renderers and run drivers cannot.
RESULT_PATHS = (
    "src/mobile_fusion/industrial", "acceptance/generated_guardrails.json",
    ":(exclude)src/mobile_fusion/industrial/video.py",
    ":(exclude)src/mobile_fusion/industrial/heldout_v2.py",
    ":(exclude)src/mobile_fusion/industrial/development_v2.py",
)


def require_guardrails(summary: dict) -> None:
    require(summary.get("paired_total_count", 0) > 0 and
            summary["paired_success_count"] / summary["paired_total_count"]
            >= GUARDRAILS["min_paired_success_rate"],
            "too few pairs where both policies succeeded for a paired comparison")


def check_heldout_v2() -> None:
    """Ticket 17F: the sealed 20-world matrix, executed once, fresh."""
    folder = ROOT / "outputs" / "generated_benchmark" / "heldout"
    report_path = folder / "report.json"
    commitment_path = (ROOT / "outputs" / "generated_benchmark" / "development" /
                       "heldout_manifest_commitment.json")
    require(report_path.is_file(), "official held-out v2 evidence is missing")
    report = json.loads(report_path.read_text())
    expected = GUARDRAILS["heldout_worlds"] * len(ORDERS) * len(POLICIES)
    validate_report(report, expected_cases=expected, fresh=True)
    require_current_source(report)
    commitment = json.loads(commitment_path.read_text())
    require(report.get("sealed_manifest_sha256") == commitment["manifest_sha256"],
            "held-out run does not match the committed sealed manifest")
    import subprocess

    development = json.loads((commitment_path.parent / "report.json").read_text())
    frozen = development["source_commit"]
    require(report.get("frozen_source_commit") == frozen,
            "held-out run does not name the 17E-approved source")
    stack = subprocess.run(
        ["git", "diff", "--quiet", frozen, report["source_commit"], "--", *RESULT_PATHS],
        cwd=ROOT)
    require(stack.returncode == 0,
            "navigation stack or guardrails changed after 17E approval (tuning)")
    summary = report["summary"]
    require_guardrails(summary)
    require(summary["risk_success_rate"] >= GUARDRAILS["min_risk_success_rate"] and
            summary["risk_contacts"] <= GUARDRAILS["max_risk_contacts"] and
            summary["median_clearance_gain_m"] >= GUARDRAILS["min_median_clearance_gain_m"] and
            summary["median_time_ratio"] <= GUARDRAILS["max_median_time_ratio"] and
            summary["median_path_ratio"] <= GUARDRAILS["max_median_path_ratio"] and
            summary["median_coverage"] >= GUARDRAILS["min_median_coverage"] and
            summary["median_map_iou"] >= GUARDRAILS["min_median_map_iou"] and
            summary["p10_coverage"] >= GUARDRAILS["min_p10_coverage"] and
            summary["p10_map_iou"] >= GUARDRAILS["min_p10_map_iou"],
            "held-out evidence misses a frozen guardrail")
    require(report["runtime_seconds"] <= GUARDRAILS["max_official_seconds"],
            "official held-out run exceeded its runtime budget")


def check_development() -> None:
    folder = ROOT / "outputs" / "generated_benchmark" / "development"
    report_path = folder / "report.json"
    proposal_path = folder / "threshold_proposal.json"
    commitment_path = folder / "heldout_manifest_commitment.json"
    require(report_path.is_file() and proposal_path.is_file() and commitment_path.is_file(),
            "development report, threshold proposal or sealed commitment is missing")
    report = json.loads(report_path.read_text())
    validate_report(report, expected_cases=32, fresh=True)
    require_current_source(report)
    summary = report["summary"]
    require_guardrails(summary)
    for key in ("risk_success_rate", "risk_contacts", "median_clearance_gain_m",
                "median_time_ratio", "median_path_ratio", "median_coverage",
                "median_map_iou", "p10_coverage", "p10_map_iou",
                "projected_official_seconds", "peak_memory_bytes"):
        require(key in summary and np.isfinite(summary[key]),
                f"development summary missing {key}")
    require(summary["risk_success_rate"] >= GUARDRAILS["min_risk_success_rate"] and
            summary["risk_contacts"] <= GUARDRAILS["max_risk_contacts"] and
            summary["median_clearance_gain_m"] >= GUARDRAILS["min_median_clearance_gain_m"] and
            summary["median_time_ratio"] <= GUARDRAILS["max_median_time_ratio"] and
            summary["median_path_ratio"] <= GUARDRAILS["max_median_path_ratio"] and
            summary["median_coverage"] >= GUARDRAILS["min_median_coverage"] and
            summary["median_map_iou"] >= GUARDRAILS["min_median_map_iou"] and
            summary["p10_coverage"] >= GUARDRAILS["min_p10_coverage"] and
            summary["p10_map_iou"] >= GUARDRAILS["min_p10_map_iou"],
            "development evidence misses a G3 guardrail")
    require(summary["projected_official_seconds"] <= GUARDRAILS["max_official_seconds"] and
            summary["peak_memory_bytes"] <= GUARDRAILS["max_memory_bytes"],
            "development projection exceeds runtime or memory budget")
    proposal = json.loads(proposal_path.read_text())
    for key, value in GUARDRAILS.items():
        if key.startswith(("min_", "max_")):
            require(key in proposal, f"threshold proposal omits {key}")
            if key.startswith("min_"):
                require(proposal[key] >= value, f"proposal weakens {key}")
            else:
                require(proposal[key] <= value, f"proposal weakens {key}")
    commitment = json.loads(commitment_path.read_text())
    require(set(commitment) == {"schema_version", "generator_version",
                                "manifest_sha256", "world_count", "orders"},
            "held-out commitment leaks seeds or has an unstable schema")
    require(commitment["world_count"] == GUARDRAILS["heldout_worlds"] and
            commitment["orders"] == GUARDRAILS["orders"] and
            len(commitment["manifest_sha256"]) == 64,
            "held-out manifest commitment is invalid")


CASES = {
    "check-industrial-generator-v2": check_generator,
    "check-industrial-global-planner-v2": check_global_planner,
    "check-industrial-navigation-stack-v2": check_navigation_stack,
    "check-industrial-benchmark-smoke-v2": check_benchmark_smoke,
    "check-industrial-development-v2": check_development,
    "check-industrial-heldout-v2": check_heldout_v2,
}


if __name__ == "__main__":
    require(len(sys.argv) == 2 and sys.argv[1] in CASES,
            f"usage: {Path(sys.argv[0]).name} <{'|'.join(CASES)}>")
    CASES[sys.argv[1]]()
    print(f"PASS {sys.argv[1]}")
