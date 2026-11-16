"""Ticket 19: one headless industrial order beside an active Project A.

Project A (the webcam teleop project) must already be running headless with its
output copied to a log inside THIS project, for example:

    cd ~/webcam-teleop-imitation && PYTHONUNBUFFERED=1 make demo \
        ARGS="--headless --secs 900" | tee ~/mobile-robot-sensor-fusion/.runtime/project_a.log

PYTHONUNBUFFERED=1 matters: through a pipe Python otherwise writes A's FPS lines
in 8 KB bursts, so they cannot be attributed to the before/during windows.

This script never writes to Project A. It reads A's FPS lines before and during
the industrial run, A's git state before and after, and samples this project's
processes for cores, memory, GPU use, webcam handles and listening ports.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FPS_LINE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?) FPS \|")


def fps_values(text: str) -> list[float]:
    """Per-interval FPS values printed by Project A in headless mode."""
    return [float(match.group(1)) for line in text.splitlines()
            if (match := FPS_LINE.match(line))]


def git_state(repo: Path) -> str:
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    # --no-optional-locks: never refresh Project A's index (no writes to A).
    status = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), "status",
                             "--porcelain"], capture_output=True, text=True, check=True).stdout
    return head + "\n" + status


def descendants(pid: int) -> set[int]:
    found, frontier = {pid}, [pid]
    while frontier:
        current = frontier.pop()
        try:
            children = Path(f"/proc/{current}/task/{current}/children").read_text().split()
        except OSError:
            continue
        for child in map(int, children):
            if child not in found:
                found.add(child)
                frontier.append(child)
    return found


def mission_processes(pids: set[int]) -> set[int]:
    """Only the industrial mission itself; wrapper processes exist briefly
    before taskset applies the core limit and would misreport affinity."""
    selected = set()
    for pid in pids:
        try:
            if (b"mobile_fusion.industrial.mission" in Path(f"/proc/{pid}/cmdline").read_bytes()
                    and Path(f"/proc/{pid}/comm").read_bytes().startswith(b"python")):
                selected.add(pid)
        except OSError:
            pass
    return selected


def _status_field(pid: int, name: str) -> str | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(name + ":"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def parse_cpu_list(text: str) -> set[int]:
    cores: set[int] = set()
    for part in text.split(","):
        if "-" in part:
            low, high = map(int, part.split("-"))
            cores.update(range(low, high + 1))
        elif part:
            cores.add(int(part))
    return cores


def sample(pids: set[int]) -> dict:
    cores: set[int] = set()
    rss = 0
    webcam: list[str] = []
    for pid in pids:
        allowed = _status_field(pid, "Cpus_allowed_list")
        if allowed:
            cores |= parse_cpu_list(allowed)
        peak = _status_field(pid, "VmHWM")
        if peak:
            rss += int(peak.split()[0]) * 1024
        try:
            for fd in Path(f"/proc/{pid}/fd").iterdir():
                target = os.readlink(fd)
                if target.startswith("/dev/video"):
                    webcam.append(target)
        except OSError:
            pass
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.split()
    gpu_pids = sorted(int(p) for p in gpu if p.isdigit() and int(p) in pids)
    listening = subprocess.run(["ss", "-ltnupH"], capture_output=True, text=True).stdout
    ports = sorted({line.split()[4] for line in listening.splitlines()
                    if any(f"pid={pid}," in line for pid in pids)})
    return {"cores": cores, "rss": rss, "webcam": webcam, "gpu": gpu_pids, "ports": ports}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a-log", type=Path, default=ROOT / ".runtime" / "project_a.log")
    parser.add_argument("--a-repo", type=Path,
                        default=Path.home() / "webcam-teleop-imitation")
    parser.add_argument("--baseline-secs", type=float, default=60.0)
    parser.add_argument("--a-process", default="teleop_il.live",
                        help="pgrep -f pattern that identifies a running Project A")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs" / "industrial_coexistence.json")
    args = parser.parse_args()

    if not args.a_log.is_file():
        sys.exit(f"Project A log {args.a_log} not found; start A headless with tee (see --help)")
    a_running = subprocess.run(["pgrep", "-f", args.a_process],
                               capture_output=True).returncode == 0
    if not a_running:
        sys.exit(f"Project A is not running (pgrep -f {args.a_process!r} found nothing)")
    probe = len(fps_values(args.a_log.read_text(errors="replace")))
    time.sleep(10)
    if len(fps_values(args.a_log.read_text(errors="replace"))) <= probe:
        sys.exit("Project A's log gained no FPS line in 10 s; restart A with "
                 "PYTHONUNBUFFERED=1 (see --help) so lines arrive as they are measured")
    a_git_before = git_state(args.a_repo)

    start = len(args.a_log.read_text(errors="replace"))
    print(f"measuring Project A alone for {args.baseline_secs:.0f} s ...", flush=True)
    time.sleep(args.baseline_secs)
    text = args.a_log.read_text(errors="replace")
    before = fps_values(text[start:])
    mark = len(text)

    trace = ROOT / ".runtime" / "coexistence_trace.npz"
    trace.unlink(missing_ok=True)
    command = ["bash", str(ROOT / "tools" / "run_isolated.sh"), str(ROOT / ".venv/bin/python"),
               "-m", "mobile_fusion.industrial.mission", "--seed", "73", "--scenario", "normal",
               "--order", "bay_a", "--policy", "risk", "--stage", "full",
               "--output", str(trace)]
    print("running one isolated industrial order beside Project A ...", flush=True)
    process = subprocess.Popen(command, cwd=ROOT)
    totals = {"cores": set(), "rss": 0, "webcam": set(), "gpu": set(), "ports": set()}
    while process.poll() is None:
        observed = sample(mission_processes(descendants(process.pid)))
        totals["cores"] |= observed["cores"]
        totals["rss"] = max(totals["rss"], observed["rss"])
        totals["webcam"].update(observed["webcam"])
        totals["gpu"].update(observed["gpu"])
        totals["ports"].update(observed["ports"])
        time.sleep(0.5)
    during = fps_values(args.a_log.read_text(errors="replace")[mark:])
    a_git_after = git_state(args.a_repo)

    sys.path.insert(0, str(ROOT / "acceptance"))
    import numpy as np
    import industrial_check

    passed = False
    if process.returncode == 0 and trace.is_file():
        with np.load(trace, allow_pickle=False) as archive:
            data = {key: archive[key].copy() for key in archive.files}
        sim, robot, _, _ = industrial_check.replay(data, seed=73, scenario="normal")
        passed = bool(industrial_check.physical_success(sim, robot, station="bay_a"))

    result = {
        "project_a_active": bool(a_running and before and during),
        "cores": sorted(totals["cores"]),
        "peak_rss_bytes": int(totals["rss"]),
        "gpu_processes": sorted(totals["gpu"]),
        "webcam_fds": sorted(totals["webcam"]),
        "shared_ports": sorted(totals["ports"]),
        "a_git_before": a_git_before,
        "a_git_after": a_git_after,
        "a_rate_before": float(np.median(before)) if before else 0.0,
        "a_rate_during": float(np.median(during)) if during else 0.0,
        "a_samples_before": len(before),
        "a_samples_during": len(during),
        "industrial_order_passed": passed,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in (
        "project_a_active", "cores", "peak_rss_bytes", "a_rate_before", "a_rate_during",
        "industrial_order_passed")}))
    print(f"wrote {output}; now run: make check-industrial-coexistence")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
