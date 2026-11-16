"""Paired generated-warehouse benchmark runner and evidence reports."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from mobile_fusion.industrial.failures import MissionFailure
from mobile_fusion.industrial.generated import (
    GENERATOR_VERSION,
    GeneratedIndustrialWorld,
    generate_world,
)
from mobile_fusion.industrial.generated_mission import run_generated_mission


SCHEMA_VERSION = 1
SOURCE_PATHS = ("src", "acceptance", "tests", "Makefile", "pyproject.toml", "uv.lock")
FAILURES = {
    "none", "generator_rejection", "no_route", "localization_divergence",
    "map_quality", "collision", "transfer", "wrong_bay", "depot_return", "stalled",
    "timeout",
}


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _trace_hash(trace: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(trace):
        value = np.asarray(trace[name])
        digest.update(name.encode())
        digest.update(value.dtype.str.encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _map_score(trace: dict[str, np.ndarray], world) -> tuple[float, float]:
    grid = np.asarray(trace["occupancy"])
    actual = world.truth_grid(origin=np.asarray(trace["map_origin"], dtype=float),
                              resolution=float(trace["map_resolution"]),
                              shape=grid.shape)
    occupied = grid == 1
    truth = actual == 1
    union = np.count_nonzero(occupied | truth)
    iou = np.count_nonzero(occupied & truth) / union if union else 0.0
    return float(np.mean(grid != -1)), float(iou)


def _replay(spec, trace: dict[str, np.ndarray], order: str) -> dict:
    world = GeneratedIndustrialWorld(spec)
    commands = np.asarray(trace["commands"], dtype=float)
    actions = np.asarray(trace["station_actions"], dtype=int)
    dt = float(trace["dt"])
    robot = [np.asarray(world.data.body("amr").xpos, dtype=float).copy()]
    for command, action in zip(commands, actions, strict=True):
        world.step(left=float(command[0]), right=float(command[1]),
                   station_action=int(action), seconds=dt)
        robot.append(np.asarray(world.data.body("amr").xpos, dtype=float).copy())
    robot_path = np.asarray(robot)
    parcel = np.asarray(world.data.body("parcel").xpos, dtype=float)
    destination = np.asarray(world.data.site(f"drop_{order}").xpos, dtype=float)
    depot = np.asarray(world.data.site("dock_depot").xpos, dtype=float)
    delivered = bool(np.linalg.norm(parcel - destination) < 0.4)
    returned = bool(np.linalg.norm(robot_path[-1, :2] - depot[:2]) < 0.5)
    coverage, map_iou = _map_score(trace, world)
    return {
        "success": delivered and returned and world.prohibited_contact_count == 0,
        "delivered": delivered,
        "returned": returned,
        "contacts": int(world.prohibited_contact_count),
        "clearance_m": float(world.min_true_clearance),
        "elapsed_s": float(len(commands) * dt),
        "path_m": float(np.linalg.norm(np.diff(robot_path[:, :2], axis=0), axis=1).sum()),
        "coverage": coverage,
        "map_iou": map_iou,
    }


def _failure(error: Exception) -> str:
    if isinstance(error, MissionFailure):
        return error.category
    return "timeout"


def _case_key(case: dict, source_identity: str) -> str:
    return hashlib.sha256(
        _canonical({"case": case, "source_identity": source_identity}).encode()
    ).hexdigest()


def _run_case(case: dict, output_folder: str, fresh: bool,
              source_identity: str) -> dict:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = "1"
    folder = Path(output_folder)
    key = _case_key(case, source_identity)
    cached = folder / "cache" / f"{key}.json"
    if not fresh and cached.is_file():
        record = json.loads(cached.read_text())
        record["cached"] = True
        return record
    starting_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record = dict(case)
    record.update(trace_sha256="", replay_verdict="not_run", replayed=False,
                  failure_category="none", success=False, contacts=0,
                  clearance_m=0.0, elapsed_s=0.0, path_m=0.0,
                  coverage=0.0, map_iou=0.0, cached=False)
    try:
        spec = generate_world(seed=int(case["seed"]), family=str(case["family"]))
        trace = run_generated_mission(spec=spec, order=str(case["order"]),
                                      policy=str(case["policy"]), late_blockage=False)
        trace_hash = _trace_hash(trace)
        traces = folder / "traces"
        traces.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(traces / f"{key}.npz", **trace)
        verdict = _replay(spec, trace, str(case["order"]))
        record.update(verdict)
        record["trace_sha256"] = trace_hash
        record["replayed"] = True
        record["replay_verdict"] = "pass" if verdict["success"] else "failed"
        mission_failure = str(np.asarray(trace.get("failure_category", "none")).item())
        if mission_failure != "none":
            record["failure_category"] = mission_failure
        elif verdict["contacts"]:
            record["failure_category"] = "collision"
        elif not verdict["delivered"]:
            record["failure_category"] = "transfer"
        elif not verdict["returned"]:
            record["failure_category"] = "depot_return"
        elif not verdict["success"]:
            record["failure_category"] = "timeout"
    except Exception as error:  # The report must preserve failed cases.
        record["failure_category"] = (
            "generator_rejection" if "spec" not in locals() else _failure(error))
        record["error"] = f"{type(error).__name__}: {error}"[-500:]
    require_failure = record["failure_category"]
    if require_failure not in FAILURES:
        raise RuntimeError(f"unclassified benchmark failure: {require_failure}")
    record["peak_rss_bytes"] = int(max(
        starting_rss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    return record


def _bootstrap(values: list[float], *, seed: int = 17) -> list[float | None]:
    if not values:
        return [None, None]
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = np.empty(1000, dtype=float)
    for index in range(len(samples)):
        samples[index] = np.mean(rng.choice(array, size=len(array), replace=True))
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def summarize_cases(cases: list[dict]) -> dict:
    """Summarize a paired case table without hiding survivor sample sizes."""
    risk = [case for case in cases if case["policy"] == "risk"]
    pairs = {}
    for case in cases:
        pairs.setdefault((case["seed"], case["family"], case["order"]), {})[
            case["policy"]] = case
    clearance_gain = []
    time_ratio = []
    path_ratio = []
    paired_total = 0
    paired_success = 0
    for policies in pairs.values():
        if set(policies) != {"baseline", "risk"}:
            continue
        paired_total += 1
        baseline, cautious = policies["baseline"], policies["risk"]
        if not baseline["success"] or not cautious["success"]:
            continue
        paired_success += 1
        clearance_gain.append(cautious["clearance_m"] - baseline["clearance_m"])
        time_ratio.append(cautious["elapsed_s"] / max(baseline["elapsed_s"], 1e-9))
        path_ratio.append(cautious["path_m"] / max(baseline["path_m"], 1e-9))

    def median(name: str, rows=risk) -> float:
        values = [float(row[name]) for row in rows]
        return float(np.median(values)) if values else 0.0

    failure_distribution = {
        category: sum(case["failure_category"] == category for case in cases)
        for category in sorted(FAILURES - {"none"})
        if any(case["failure_category"] == category for case in cases)
    }
    return {
        "risk_success_rate": float(np.mean([case["success"] for case in risk])) if risk else 0.0,
        "risk_contacts": int(sum(case["contacts"] for case in risk)),
        "paired_total_count": paired_total,
        "paired_success_count": paired_success,
        "paired_failure_count": paired_total - paired_success,
        "median_clearance_gain_m": float(np.median(clearance_gain)) if clearance_gain else 0.0,
        "median_time_ratio": float(np.median(time_ratio)) if time_ratio else 0.0,
        "median_path_ratio": float(np.median(path_ratio)) if path_ratio else 0.0,
        "median_coverage": median("coverage"),
        "median_map_iou": median("map_iou"),
        "p10_coverage": float(np.quantile([case["coverage"] for case in risk], 0.1)) if risk else 0.0,
        "p10_map_iou": float(np.quantile([case["map_iou"] for case in risk], 0.1)) if risk else 0.0,
        "failure_distribution": failure_distribution,
        "confidence_95": {
            "risk_success_rate": _bootstrap([float(case["success"]) for case in risk]),
            "clearance_gain_m": _bootstrap(clearance_gain),
            "time_ratio": _bootstrap(time_ratio),
            "path_ratio": _bootstrap(path_ratio),
        },
    }


def _svg(title: str, values: list[float]) -> str:
    maximum = max([abs(value) for value in values] + [1e-9])
    bars = []
    for index, value in enumerate(values):
        height = 120 * abs(value) / maximum
        x = 45 + index * max(12, 220 // max(len(values), 1))
        bars.append(f'<rect x="{x}" y="{160-height:.1f}" width="9" height="{height:.1f}" fill="#e0a52b"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="320" height="200">'
            '<rect width="320" height="200" fill="#20272c"/>'
            f'<text x="18" y="26" fill="white" font-size="16">{title}</text>'
            '<line x1="35" y1="160" x2="305" y2="160" stroke="#d6dde1"/>'
            + "".join(bars) + '</svg>\n')


def write_inventory(output: Path, *, extra_names: tuple[str, ...] = ()) -> None:
    """Write hashes of compact public evidence without embedding sealed data."""
    names = (
        "report.json", "cases.csv", "report.md", "success.svg",
        "clearance.svg", "map_iou.svg", "path.svg",
    ) + extra_names
    lines = []
    for name in names:
        path = output / name
        if path.is_file():
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}")
    (output / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def write_reports(output: Path, report: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    fieldnames = sorted({key for case in report["cases"] for key in case})
    with (output / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report["cases"])
    summary = report["summary"]
    source_hash = report.get("source_diff_sha256") or "clean"
    confidence = summary.get("confidence_95", {})
    distribution = summary.get("failure_distribution", {})
    lines = [
        "# Generated warehouse benchmark", "",
        f"Cases: {report['case_count']}",
        f"Fresh physics replays: {report['replay_count']}",
        f"Runtime (seconds): {report.get('runtime_seconds', 0.0):.3f}",
        f"Source commit: `{report.get('source_commit', 'unknown')}`",
        f"Dirty worktree: {'yes' if report.get('source_dirty', False) else 'no'}",
        f"Source diff/content SHA-256: `{source_hash}`", "",
        "## Outcomes", "",
        f"Risk success: {summary['risk_success_rate']:.3f}",
        f"Risk contacts: {summary['risk_contacts']}",
        ("Successful paired samples / total paired samples: "
         f"{summary.get('paired_success_count', 0)} / {summary.get('paired_total_count', 0)}"),
        f"Median clearance gain (m): {summary['median_clearance_gain_m']:.3f}",
        f"Median time ratio: {summary['median_time_ratio']:.3f}",
        f"Median path ratio: {summary['median_path_ratio']:.3f}",
        f"Median coverage: {summary['median_coverage']:.3f}",
        f"Median map IoU: {summary['median_map_iou']:.3f}", "",
        "## Confidence intervals (bootstrap 95%)", "",
    ]
    for name, interval in sorted(confidence.items()):
        lines.append(f"- {name}: {interval}")
    lines.extend(["", "## Failure distribution", ""])
    if distribution:
        for name, count in sorted(distribution.items()):
            lines.append(f"- {name}: {count}")
    else:
        lines.append("- none: 0")
    lines.append("")
    (output / "report.md").write_text("\n".join(lines))
    plot_values = {
        "success.svg": [float(case["success"]) for case in report["cases"]],
        "clearance.svg": [case["clearance_m"] for case in report["cases"]],
        "map_iou.svg": [case["map_iou"] for case in report["cases"]],
        "path.svg": [case["path_m"] for case in report["cases"]],
    }
    for name, values in plot_values.items():
        (output / name).write_text(_svg(name.removesuffix(".svg"), values))
    write_inventory(output)


def _source_revision(root: Path) -> tuple[str, bool, str | None]:
    """Return HEAD plus a deterministic hash of tracked and untracked changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
            text=True, check=True).stdout.strip()
        # Only code defines the source identity; generated evidence does not.
        diff = subprocess.run(
            ["git", "diff", "--no-ext-diff", "--binary", "HEAD", "--", *SOURCE_PATHS],
            cwd=root, capture_output=True, check=True).stdout
        untracked_output = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "-z", "--",
             *SOURCE_PATHS],
            cwd=root, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True, "unknown"
    untracked = sorted(path for path in untracked_output.split(b"\0") if path)
    if not diff and not untracked:
        return commit, False, None
    digest = hashlib.sha256()
    digest.update(b"tracked-diff\0")
    digest.update(diff)
    for raw_name in untracked:
        name = os.fsdecode(raw_name)
        digest.update(b"untracked\0")
        digest.update(raw_name)
        digest.update(b"\0")
        digest.update((root / name).read_bytes())
    return commit, True, digest.hexdigest()


def run_benchmark(*, entries: list[dict], orders, policies, workers: int,
                  fresh: bool, output_dir: Path) -> dict:
    """Run a complete paired matrix and write content-addressed evidence."""
    output = Path(output_dir)
    if not entries or not 1 <= workers <= 4:
        raise ValueError("benchmark needs entries and one to four workers")
    if tuple(orders) != ("bay_a", "bay_c") or tuple(policies) != ("baseline", "risk"):
        raise ValueError("benchmark matrix must use the frozen orders and policies")
    cases = [dict(seed=int(entry["seed"]), family=str(entry["family"]),
                  order=order, policy=policy)
             for entry in entries for order in orders for policy in policies]
    manifest = {"generator_version": GENERATOR_VERSION, "entries": entries,
                "orders": list(orders), "policies": list(policies)}
    manifest_hash = hashlib.sha256(_canonical(manifest).encode()).hexdigest()
    source_commit, source_dirty, source_diff_sha256 = _source_revision(
        Path(__file__).resolve().parents[3])
    source_identity = source_commit + (
        f":{source_diff_sha256}" if source_diff_sha256 is not None else "")
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(
            _run_case, case, str(output), fresh, source_identity) for case in cases]
        results = [future.result() for future in futures]
    results.sort(key=lambda case: (case["seed"], case["family"],
                                   case["order"], case["policy"]))
    report = {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "manifest_sha256": manifest_hash,
        "source_commit": source_commit,
        "source_dirty": source_dirty,
        "source_diff_sha256": source_diff_sha256,
        "fresh": bool(fresh),
        "workers": workers,
        "gpu_used": False,
        "case_count": len(results),
        "replay_count": sum(bool(case.get("replayed")) for case in results),
        "cases": results,
        "failures": [case for case in results if case["failure_category"] != "none"],
        "summary": summarize_cases(results),
        "runtime_seconds": float(time.perf_counter() - started),
        "artifacts": {
            "json": "report.json", "csv": "cases.csv", "markdown": "report.md",
            "plots": ["success.svg", "clearance.svg", "map_iou.svg", "path.svg"],
            "inventory": "SHA256SUMS",
        },
    }
    report["report_id"] = hashlib.sha256(_canonical(report).encode()).hexdigest()
    write_reports(output, report)
    return report
