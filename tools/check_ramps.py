#!/usr/bin/env python3
"""Cross the campus ramp with Nav2 and check the ramp is never marked as an obstacle (ticket 44).

Pass rules, fixed before the first run, for every one of ``REPEATS`` drives:
  * the destination beyond the ramp is reached, within the entrance radius,
  * the chassis rises at least 0.42 m (it really went over),
  * no collision (wheels and caster may touch the ramp surfaces),
  * the local costmap covered the ramp and never held a lethal cell inside it,
  * a complete simulator record.
Negative control: one drive with the old height-cut projection must mark the ramp.
The costmap lives in the odom frame, which starts at the configured spawn pose and
so matches the world to within the drift of this short drive; cells within
``EDGE_MARGIN_M`` of the ramp's sides are not judged.
"""
import argparse
from collections import deque
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import check_campus_route as route  # noqa: E402
from patrol_worlds import campus, campus_nav  # noqa: E402

REPEATS = 5
MIN_RISE_M = 0.42
EDGE_MARGIN_M = 0.5
MIN_COSTMAPS_ON_RAMP = 5
START = (-10.0, 0.0)
TOP = (1.0, 0.0)
GOAL = (13.0, 0.0)
CONTROL_SIM_LIMIT_S = 90.0


def _stamp(message):
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


def _lethal_coordinates(message, rect):
    """Lethal costmap cell centres inside ``rect``, in the costmap's frame."""
    info = message.info
    x0, y0, width, height = rect
    cells = []
    for row in range(max(0, int((y0 - info.origin.position.y) / info.resolution)), info.height):
        y = info.origin.position.y + (row + 0.5) * info.resolution
        if y > y0 + height:
            break
        for col in range(max(0, int((x0 - info.origin.position.x) / info.resolution)), info.width):
            x = info.origin.position.x + (col + 0.5) * info.resolution
            if x > x0 + width:
                break
            if x >= x0 and y >= y0 and message.data[row * info.width + col] >= 100:
                cells.append({"x": x, "y": y})
    return cells


def run_case(run_dir, projection="ramp_safe", sim_limit_s=route.SIM_TIME_LIMIT_S):
    from nav_msgs.msg import Odometry
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    layout = campus.load_layout()
    layout["robot_spawn"] = [*START, 0.0]
    x, y, length, width = campus_nav.ramp_rect(layout)
    interior = [x, y + EDGE_MARGIN_M, length, width - 2 * EDGE_MARGIN_M]
    seen = {"on_ramp": 0, "worst_lethal": 0, "diagnostic_lethal": 0}
    latest_pose = None
    scans = deque()

    def watch(node):
        def on_pose(message):
            nonlocal latest_pose
            pose = message.pose.pose
            q = pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            latest_pose = {"stamp": _stamp(message), "x": pose.position.x, "y": pose.position.y, "yaw": yaw}

        def on_scan(message):
            stamp = _stamp(message)
            scans.append({"stamp": stamp, "angle_min": message.angle_min,
                          "angle_increment": message.angle_increment,
                          "ranges": [value if math.isfinite(value) else None for value in message.ranges]})
            while scans and scans[0]["stamp"] < stamp - 1.0:
                scans.popleft()

        def on_costmap(message):
            info = message.info
            covered, lethal = campus_nav.lethal_cells(
                {"origin": (info.origin.position.x, info.origin.position.y), "resolution": info.resolution,
                 "width": info.width, "height": info.height, "data": message.data}, interior)
            seen["on_ramp"] += covered > 0
            seen["worst_lethal"] = max(seen["worst_lethal"], lethal)
            if lethal > seen["diagnostic_lethal"]:
                sim_time = _stamp(message)
                diagnostic = {"sim_time": sim_time, "cells_odom": _lethal_coordinates(message, interior),
                              "robot_pose": latest_pose,
                              "scans": [scan for scan in scans if sim_time - 1.0 <= scan["stamp"] <= sim_time]}
                (run_dir / "lethal.json").write_text(json.dumps(diagnostic, indent=2, allow_nan=False) + "\n")
                seen["diagnostic_lethal"] = lethal
        node.create_subscription(Odometry, "/odometry/local", on_pose, 10)
        node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
        node.create_subscription(OccupancyGrid, "/local_costmap/costmap", on_costmap, 10)

    succeeded, detail, _probe, record = route.drive(
        run_dir, layout, [TOP, GOAL], campus_nav.static_grid(layout, ramp_drivable=True),
        launch_args=[f"projection:={projection}"], probe_keepout=False, watch=watch, sim_limit_s=sim_limit_s)
    poses = record["poses"]
    collisions, partners = campus_nav.count_collisions(record["contacts"], ramp_drivable=True)
    rise = max(p["z"] for p in poses) - poses[0]["z"] if poses else 0.0
    failures = campus_nav.record_problems(START, record)
    if not succeeded:
        failures.append("navigation did not finish: " + detail)
    if not any(math.dist((p["x"], p["y"]), GOAL) <= campus_nav.ENTRANCE_RADIUS_M for p in poses):
        failures.append("the destination beyond the ramp was not reached")
    if rise < MIN_RISE_M:
        failures.append(f"the chassis rose only {rise:.2f} m")
    if collisions:
        failures.append(f"{collisions} collision(s) with {', '.join(partners)}")
    if seen["on_ramp"] < MIN_COSTMAPS_ON_RAMP:
        failures.append(f"only {seen['on_ramp']} costmaps covered the ramp")
    if seen["worst_lethal"]:
        failures.append(f"the ramp was marked as an obstacle ({seen['worst_lethal']} lethal cells at worst)")
    return {"projection": projection, "pass": not failures, "failures": failures, "rise_m": round(rise, 3),
            "costmaps_on_ramp": seen["on_ramp"], "worst_lethal_cells": seen["worst_lethal"], "run_dir": str(run_dir)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs/campus" / f'ramps-{time.strftime("%Y%m%d-%H%M%S")}')
    parser.add_argument("--repeats", type=int, default=REPEATS, help="fewer than the rule's 5 cannot report ok")
    args = parser.parse_args()
    route.prepare_environment(args.run_root)

    results = []
    for index in range(args.repeats):
        results.append(run_case(args.run_root / f"repeat{index + 1}"))
        print("check-ramps: " + json.dumps(results[-1], sort_keys=True), flush=True)
    control = run_case(args.run_root / "control", projection="naive", sim_limit_s=CONTROL_SIM_LIMIT_S)
    print("check-ramps negative control: " + json.dumps(control, sort_keys=True), flush=True)
    (args.run_root / "summary.json").write_text(json.dumps({"repeats": results, "control": control}, indent=2) + "\n")

    problems = [f"repeat {i + 1}: " + "; ".join(r["failures"]) for i, r in enumerate(results) if not r["pass"]]
    if args.repeats < REPEATS:
        problems.append(f"only {args.repeats} of {REPEATS} repeats were run")
    if not control["worst_lethal_cells"]:
        problems.append("negative control: the height-cut projection did not mark the ramp, so the check proves nothing")
    for problem in problems:
        print("FAIL:", problem)
    print(f"check-ramps: {'ok' if not problems else f'{len(problems)} failure(s)'}; folder {args.run_root}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
