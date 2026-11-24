"""Ticket 29: every candidate of the rule either has a complete result in the harness or a recorded build failure with its error text."""
import json
from pathlib import Path

FAILURES_PATH = Path("acceptance/bakeoff_build_failures.json")


def latest_results(results_root, seeds):
    """{candidate: {seed: row}} from the newest non-dev summary that holds each candidate, rows as written by check-bakeoff."""
    found = {}
    for summary in sorted(Path(results_root).glob("2*/summary.json")):
        s = json.loads(summary.read_text())
        if s.get("dev"):
            continue
        for name, by_seed in s["candidates"].items():
            if by_seed:
                found[name] = (summary.parent.name, by_seed)
    return found


def check_extra(root, candidates, seeds, results_root=None):
    """Returns (problems, status) where status maps candidate -> 'result <folder>' or 'build failure recorded'."""
    root = Path(root)
    results_root = Path(results_root) if results_root else root / "outputs/bakeoff"
    results = latest_results(results_root, seeds)
    path = root / FAILURES_PATH
    failures = json.loads(path.read_text()) if path.exists() else {}
    problems, status = [], {}
    for name in candidates:
        if name in results:
            folder, by_seed = results[name]
            lacking = [s for s in seeds if str(s) not in by_seed or any(by_seed[str(s)].get(k) is None for k in ("ate_rmse", "real_time_factor", "cpu_cores"))]
            if lacking:
                problems.append(f"{name}: the result in {folder} lacks a complete row for seeds {lacking}")
            else:
                status[name] = f"result {folder}"
        elif name in failures:
            f = failures[name]
            if not str(f.get("error_text", "")).strip() or not str(f.get("command", "")).strip():
                problems.append(f"{name}: the recorded build failure has no command or no error text")
            else:
                status[name] = "build failure recorded"
        else:
            problems.append(f"{name}: neither a result in the harness nor a recorded build failure with its error text")
    return problems, status
