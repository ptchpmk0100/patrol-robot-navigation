#!/usr/bin/env python3
"""Load the draft campus headless and verify a ground-truth-guided ramp crossing.

Limits fixed before the first run:
  * simulation time at most 70 s (120 s wall-clock startup/run cap),
  * absolute roll and pitch at most 12 degrees,
  * measured chassis rise at least 0.42 m while over the 0.5 m flat top,
  * far-side chassis height within 0.12 m of its settled ground height,
  * zero counted collisions.

Wheel/caster contact with the named ramp driving surfaces is ground contact, not
a collision. Chassis contact with those surfaces, including their sides, still
counts. The negative control adds a wall across the flat top and must fail with
a counted collision. The two simulations run sequentially.
"""
import argparse
import atexit
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_worlds import campus  # noqa: E402

# These are pass rules, deliberately stated before any simulation is started.
SIM_TIME_LIMIT_S = 70.0
WALL_TIME_CAP_S = 120.0
TIP_LIMIT_DEG = 12.0
TOP_MIN_RISE_M = 0.42
GROUND_HEIGHT_TOLERANCE_M = 0.12
DRIVE_SPEED_MPS = 0.5
CONTACT_EPISODE_GAP_S = 0.2
RAMP_SURFACES = {"campus_ramp_up", "campus_ramp_top", "campus_ramp_down"}
GROUND_ENTITIES = {"ground"}
GROUND_CONTACT_LINKS = ("::left_wheel::", "::right_wheel::", "::caster::")
MUTANT_WALL = "campus_mutant_wall"


def _angles(q):
    x, y, z, w = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def _robot_collision(contact):
    for collision in contact.get("collisions", []):
        if collision.split("::", 1)[0] == "patrol_bot":
            return collision
    return ""


def _count_collisions(rows):
    last, episodes, partners = {}, 0, set()
    for row in sorted(rows, key=lambda r: r.get("t", 0.0)):
        entities = row.get("entities", [])
        if "patrol_bot" not in entities:
            continue
        robot_collision = _robot_collision(row)
        for other in (entity for entity in entities if entity != "patrol_bot"):
            if other in GROUND_ENTITIES:
                continue
            if other in RAMP_SURFACES and any(link in robot_collision for link in GROUND_CONTACT_LINKS):
                continue
            if other not in last or row["t"] - last[other] > CONTACT_EPISODE_GAP_S:
                episodes += 1
            last[other] = row["t"]
            partners.add(other)
    return episodes, sorted(partners)


def negative_control_problems(mutant):
    """Return failures in the mutant decision without needing a simulator."""
    problems = []
    if mutant["pass"]:
        problems.append("negative control unexpectedly passed")
    if MUTANT_WALL not in mutant.get("collided_with", []):
        problems.append("negative-control wall was not counted as a collision")
    return problems


def _stop(proc, sig=signal.SIGINT, timeout=15):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, sig)
        proc.wait(timeout=timeout)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)


active = []


def _cleanup():
    for proc in reversed(active):
        _stop(proc)


atexit.register(_cleanup)


def _record_rows(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def run_case(run_dir, mutant, env):
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.msgs10.twist_pb2 import Twist
    from gz.transport13 import Node

    run_dir.mkdir(parents=True, exist_ok=False)
    built = campus.build_world(mutant=mutant)
    world_path = run_dir / "world.sdf"
    world_path.write_text(built.sdf)
    record_path = run_dir / "run_record.jsonl"
    log = open(run_dir / "gz.log", "w")
    sim = subprocess.Popen(["gz", "sim", "-s", "-r", "--headless-rendering", "-v", "1", str(world_path)],
                           env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    active.append(sim)
    recorder = subprocess.Popen(["python3", str(ROOT / "ros2_ws/src/patrol_sim/scripts/recorder.py"),
                                 "--world", built.metadata["name"], "--seed", "41", "--out", str(record_path)],
                                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    active.append(recorder)

    node = Node()
    publisher = node.advertise("/cmd_vel", Twist)
    lock = threading.Lock()
    state = {"pose": None, "first_t": None, "samples": []}

    def on_pose(msg):
        for pose in msg.pose:
            if pose.name != "patrol_bot":
                continue
            stamp = pose.header.stamp if pose.HasField("header") else msg.header.stamp
            t = stamp.sec + stamp.nsec * 1e-9
            q = pose.orientation
            roll, pitch, yaw = _angles((q.x, q.y, q.z, q.w))
            sample = {"t": t, "x": pose.position.x, "y": pose.position.y, "z": pose.position.z,
                      "roll": roll, "pitch": pitch, "yaw": yaw}
            with lock:
                state["pose"] = sample
                state["first_t"] = t if state["first_t"] is None else state["first_t"]
                state["samples"].append(sample)

    node.subscribe(Pose_V, f'/world/{built.metadata["name"]}/dynamic_pose/info', on_pose)
    started_wall = time.time()
    while True:
        with lock:
            pose = dict(state["pose"]) if state["pose"] else None
            first_t = state["first_t"]
        if pose is not None:
            break
        if sim.poll() is not None or time.time() - started_wall > 30.0:
            break
        time.sleep(0.05)

    loaded = pose is not None and sim.poll() is None
    baseline_z = pose["z"] if pose else None
    reached_far = False
    if loaded:
        settle_until = first_t + 1.5
        end_x = built.metadata["ramp_surfaces"][-1]["pose"][0] + built.metadata["ramp_surfaces"][-1]["size"][0] / 2 + 1.0
        while time.time() - started_wall <= WALL_TIME_CAP_S:
            with lock:
                pose = dict(state["pose"])
            elapsed = pose["t"] - first_t
            if elapsed > SIM_TIME_LIMIT_S or sim.poll() is not None:
                break
            command = Twist()
            if pose["t"] >= settle_until:
                if baseline_z is None or abs(pose["x"] - built.metadata["robot_spawn"][0]) < 0.2:
                    baseline_z = pose["z"]
                yaw_error = math.atan2(math.sin(pose["yaw"]), math.cos(pose["yaw"]))
                command.linear.x = DRIVE_SPEED_MPS
                command.angular.z = max(-0.6, min(0.6, -1.4 * pose["y"] - 2.0 * yaw_error))
            publisher.publish(command)
            if pose["x"] >= end_x and baseline_z is not None and abs(pose["z"] - baseline_z) <= GROUND_HEIGHT_TOLERANCE_M:
                reached_far = True
                break
            time.sleep(0.04)
        publisher.publish(Twist())
        time.sleep(0.5)

    _stop(recorder)
    _stop(sim)
    log.close()
    rows = _record_rows(record_path)
    contacts = [row for row in rows if row.get("type") == "contact"]
    collisions, partners = _count_collisions(contacts)
    with lock:
        samples = list(state["samples"])
    top = built.metadata["ramp_surfaces"][1]
    top_lo = top["pose"][0] - top["size"][0] / 2
    top_hi = top["pose"][0] + top["size"][0] / 2
    top_samples = [p for p in samples if top_lo <= p["x"] <= top_hi]
    max_top_rise = max((p["z"] - baseline_z for p in top_samples), default=None) if baseline_z is not None else None
    max_tip_deg = max((math.degrees(max(abs(p["roll"]), abs(p["pitch"]))) for p in samples), default=None)
    sim_elapsed = samples[-1]["t"] - samples[0]["t"] if len(samples) >= 2 else None
    failures = []
    if not loaded:
        failures.append("world did not load and publish the robot pose")
    if max_top_rise is None or max_top_rise < TOP_MIN_RISE_M:
        failures.append(f"flat-top rise {max_top_rise} m is below {TOP_MIN_RISE_M} m")
    if not reached_far:
        failures.append(f"far side was not reached at ground height within {SIM_TIME_LIMIT_S} simulation seconds")
    if sim_elapsed is None or sim_elapsed > SIM_TIME_LIMIT_S:
        failures.append(f"elapsed simulation time {sim_elapsed} exceeds {SIM_TIME_LIMIT_S} s")
    if max_tip_deg is None or max_tip_deg > TIP_LIMIT_DEG:
        failures.append(f"maximum roll/pitch {max_tip_deg} deg exceeds {TIP_LIMIT_DEG} deg")
    if collisions:
        failures.append(f"{collisions} collision episode(s) with {partners}")
    return {"mutant": mutant, "loaded": loaded, "pass": not failures, "failures": failures,
            "baseline_z_m": baseline_z, "max_top_rise_m": max_top_rise, "reached_far_ground": reached_far,
            "max_tip_deg": max_tip_deg, "sim_elapsed_s": sim_elapsed, "collisions": collisions,
            "collided_with": partners, "run_dir": str(run_dir)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=ROOT / "outputs/campus" / f'check-{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}')
    args = parser.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=False)
    run_id = f"campus-{os.getpid()}"
    env = dict(os.environ, GZ_PARTITION=run_id, GZ_SIM_RESOURCE_PATH=str(ROOT / "ros2_ws/src/patrol_sim/models"))
    os.environ.update(GZ_PARTITION=run_id, GZ_SIM_RESOURCE_PATH=env["GZ_SIM_RESOURCE_PATH"])

    normal = run_case(args.run_root / "normal", False, env)
    print("normal:", json.dumps(normal, sort_keys=True), flush=True)
    mutant = run_case(args.run_root / "mutant", True, env)
    print("mutant:", json.dumps(mutant, sort_keys=True), flush=True)
    (args.run_root / "summary.json").write_text(json.dumps({"limits": {
        "simulation_time_s": SIM_TIME_LIMIT_S, "wall_time_cap_s": WALL_TIME_CAP_S,
        "tip_deg": TIP_LIMIT_DEG, "top_min_rise_m": TOP_MIN_RISE_M,
        "ground_height_tolerance_m": GROUND_HEIGHT_TOLERANCE_M},
        "normal": normal, "mutant": mutant}, indent=2) + "\n")

    problems = []
    if not normal["pass"]:
        problems.append("normal crossing failed: " + "; ".join(normal["failures"]))
    problems.extend(negative_control_problems(mutant))
    if problems:
        for problem in problems:
            print("FAIL:", problem, flush=True)
        print(f"check-campus: {len(problems)} failure(s); folder {args.run_root}")
        return 1
    print(f"check-campus: ok; folder {args.run_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
