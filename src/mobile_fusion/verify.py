"""Independent checks: verdicts come from MuJoCo state and host observations."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

from mobile_fusion.benchmark import score_trials
from mobile_fusion.world import Rover


MAX_RSS_KIB = 4 * 1024 * 1024


def _device_fds() -> list[str]:
    found = []
    for fd in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target.startswith("/dev/video") or target.startswith("/dev/nvidia"):
            found.append(target)
    return found


def _spike(fault: str | None) -> tuple[bool, dict]:
    rover = Rover()
    start = rover.data.qpos[:3].copy()
    begin = time.perf_counter()
    if fault != "stationary":
        rover.drive(left=2.0, right=2.0, seconds=2.0)
    truth = rover.data.qpos[:3].copy()
    seconds = time.perf_counter() - begin
    distance = float(np.linalg.norm(truth[:2] - start[:2]))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    devices = _device_fds()
    report = {"distance_m": round(distance, 4), "simulated_s": round(float(rover.data.time), 3),
              "wall_s": round(seconds, 4), "peak_rss_kib": rss,
              "forbidden_devices": devices}
    ok = distance > 0.15 and rover.data.time >= 2.0 - 1e-6 and rss < MAX_RSS_KIB and not devices
    return ok, report


def _isolation() -> tuple[bool, dict]:
    affinity = sorted(os.sched_getaffinity(0))
    nice = os.getpriority(os.PRIO_PROCESS, 0)
    cgroup_lines = Path("/proc/self/cgroup").read_text().splitlines()
    unified = next((line.split("::", 1)[1] for line in cgroup_lines if "::" in line), None)
    memory_limit = None
    if unified is not None:
        raw = (Path("/sys/fs/cgroup") / unified.lstrip("/") / "memory.max").read_text().strip()
        if raw.isdigit():
            memory_limit = int(raw)
    devices = _device_fds()
    socket_fds = []
    for fd in Path("/proc/self/fd").iterdir():
        try:
            if os.readlink(fd).startswith("socket:"):
                socket_fds.append(fd.name)
        except OSError:
            pass
    report = {"affinity": affinity, "nice": nice, "memory_max_bytes": memory_limit,
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
              "forbidden_devices": devices, "socket_fds": socket_fds}
    ok = (affinity == [8, 9, 10, 11] and nice >= 10
          and memory_limit is not None and memory_limit <= 4 * 1024 ** 3
          and report["cuda_visible_devices"] == "-1" and report["ros_domain_id"] == "42"
          and not devices and not socket_fds)
    return ok, report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", required=True, choices=["spike", "benchmark", "isolation"])
    p.add_argument("--fault", choices=["stationary"])
    p.add_argument("--seeds", type=int, default=50)
    args = p.parse_args(argv)
    if args.case == "spike":
        ok, report = _spike(args.fault)
    elif args.case == "benchmark":
        report = score_trials(range(args.seeds))
        report["forbidden_devices"] = _device_fds()
        report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ok = (report["accuracy_pass"] and report["calibration_pass"]
              and report["wrong_noise_rejected"] and not report["forbidden_devices"]
              and report["peak_rss_kib"] < MAX_RSS_KIB)
    else:
        ok, report = _isolation()
    print(json.dumps({"verdict": "PASS" if ok else "FAIL", **report}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
