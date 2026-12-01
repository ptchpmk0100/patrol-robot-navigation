#!/usr/bin/env python3
"""Check campus GNSS plumbing or, after owner approval, proposed accuracy limits.

Both modes drive the same fixed route (the driver, not the estimator, steers on
simulator truth) and fail on broken plumbing. Smoke mode does not retain truth
or estimate samples and does not call the scorer; its only report against truth
is one boolean, whether the estimate stayed within 10 m.
"""

import argparse
import atexit
from collections import deque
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

from patrol_gnss.core import (PROPOSED_LIMITS, dropout_zone_at, gnss_outage_failures,  # noqa: E402
                              mutant_offset_estimates, position_at_timestamp, route_window, score_run)
from patrol_worlds import campus  # noqa: E402

SIM_TIME_LIMIT_S = 240.0
WALL_TIME_CAP_S = 360.0
WAYPOINT_TOLERANCE_M = 0.65
DRIVE_SPEED_MPS = 0.6
SETTLE_WALL_S = 2.0
PUBLISHER_DISCOVERY_TIMEOUT_S = 60.0
PUBLISHER_DISCOVERY_SETTLE_S = 1.0

EXPECTED_PUBLISHERS = {
    "/clock": 1,
    "/cmd_vel": 1,
    "/gnss/raw": 1,
    "/gnss/fix": 1,
    "/wheel/odom": 1,
    "/imu/data": 1,
    "/odometry/map": 1,
    "/odometry/local": 1,
    "/odometry/gps": 1,
    "/gnss/dropout_status": 1,
    "/diagnostics": 2,
}
EXPECTED_WIRING = {
    "/navsat_transform": ({"/gnss/fix", "/odometry/map"}, {"/odometry/gps"}),
    "/ekf_map": ({"/imu/data", "/odometry/gps", "/wheel/odom"}, {"/odometry/map"}),
}

active = []


class PublisherIsolationError(RuntimeError):
    """The run cannot safely start because its ROS graph is not isolated."""


def ros_domain_id_for(process_id):
    """Map a run process to one of ROS 2's non-default domain IDs 1..101."""
    return int(process_id) % 101 + 1


def ros_environment_for_run(process_id, run_root):
    """Return the ROS isolation and writable logging environment for one run."""
    return {
        "ROS_DOMAIN_ID": str(ros_domain_id_for(process_id)),
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
        "ROS_LOG_DIR": str(run_root / "ros_logs"),
    }


def publisher_count_problems(actual, expected):
    """Describe topics whose publisher count exceeds the isolated-run limit."""
    return [
        f"{topic} has {actual.get(topic, 0)} publishers; expected at most {limit}"
        for topic, limit in expected.items()
        if actual.get(topic, 0) > limit
    ]


def include_run_problems(verdict, problems):
    """Make scored mode inherit every failure found by the plumbing run."""
    combined = {**verdict, "failures": [*verdict["failures"], *problems]}
    combined["pass"] = not combined["failures"]
    return combined


def stop_process_group(proc, timeout=20):
    """SIGINT a launch's process group, then kill whatever is left, leader alive or not."""
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=timeout)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # children that outlived the leader
    except ProcessLookupError:
        pass
    proc.wait(timeout=10)


def _cleanup():
    while active:
        stop_process_group(active.pop())


atexit.register(_cleanup)


def _handle_shutdown_signal(signum, _frame):
    _cleanup()
    raise SystemExit(128 + signum)


def _yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def _stamp(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def _rate(stats):
    if stats["count"] < 2 or stats["last"] <= stats["first"]:
        return 0.0
    return (stats["count"] - 1) / (stats["last"] - stats["first"])


def _verify_isolated_publishers(node, rclpy):
    deadline = time.monotonic() + PUBLISHER_DISCOVERY_TIMEOUT_S
    complete_since = None
    counts = {}
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
        counts = {topic: len(node.get_publishers_info_by_topic(topic)) for topic in EXPECTED_PUBLISHERS}
        problems = publisher_count_problems(counts, EXPECTED_PUBLISHERS)
        if problems:
            raise PublisherIsolationError("; ".join(problems))
        if all(counts[topic] >= expected for topic, expected in EXPECTED_PUBLISHERS.items()):
            complete_since = complete_since or time.monotonic()
            if time.monotonic() - complete_since >= PUBLISHER_DISCOVERY_SETTLE_S:
                return
        else:
            complete_since = None
    missing = [topic for topic, expected in EXPECTED_PUBLISHERS.items() if counts.get(topic, 0) < expected]
    raise PublisherIsolationError("required publishers were not discovered: " + ", ".join(missing))


def _wiring_problems(node):
    """Check that the fusion nodes are connected to the topics they must use."""
    problems = []
    for name, (subscribers, publishers) in EXPECTED_WIRING.items():
        try:
            seen_in = {topic for topic, _ in node.get_subscriber_names_and_types_by_node(name[1:], "/")}
            seen_out = {topic for topic, _ in node.get_publisher_names_and_types_by_node(name[1:], "/")}
        except Exception as exc:  # rclpy graph exceptions vary by installed RMW
            problems.append(f"node graph unavailable for {name}: {exc}")
            continue
        for direction, required, seen in (("subscribers", subscribers, seen_in), ("publishers", publishers, seen_out)):
            if not required <= seen:
                problems.append(f"{name} {direction} missing {sorted(required - seen)}")
    return problems


def run_route(run_root, keep_samples):
    """Drive the fixed route once; return (result, truth samples, estimate samples, zones)."""
    os.environ.update(ros_environment_for_run(os.getpid(), run_root))
    signal.signal(signal.SIGINT, _handle_shutdown_signal)
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)

    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Imu, NavSatFix
    from std_msgs.msg import String

    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.transport13 import Node as GzNode

    run_root.mkdir(parents=True, exist_ok=False)
    (run_root / "ros_logs").mkdir()
    built = campus.build_world()
    zones = built.metadata["gnss_dropout_zones"]
    world_path = run_root / "campus.sdf"
    world_path.write_text(built.sdf)
    launch_log = open(run_root / "launch.log", "w")
    os.environ["GZ_PARTITION"] = f"gnss-{os.getpid()}"
    launch = subprocess.Popen(
        ["ros2", "launch", "patrol_sim", "campus_gnss.launch.py",
         f"world:={world_path}", f"layout:={campus.LAYOUT_FILE}", "seed:=42"],
        env=dict(os.environ), stdout=launch_log, stderr=subprocess.STDOUT, start_new_session=True)
    active.append(launch)

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("check_gnss")
    publisher = node.create_publisher(Twist, "/cmd_vel", 10)
    topic_stats = {name: {"count": 0, "first": None, "last": None}
                   for name in ("gnss_raw", "gnss_fix", "navsat_output", "wheel_odom", "imu", "estimate")}
    state = {"truth": None, "status": {}, "estimate_finite": True, "estimate_seen": False,
             "within_10m": True, "sanity_seen": False, "fix_inside": 0,
             "raw_covariance": None, "forwarded_covariance": None,
             "drive_start": None, "drive_end": None}
    truth_samples = [] if keep_samples else None
    estimate_samples = [] if keep_samples else None
    zone_timeline = []                       # (t, inside a dropout zone) along the drive
    gnss_stamps = {"/gnss/fix": [], "/odometry/gps": []}
    recent_truth = deque(maxlen=1024)
    pending_estimates = deque()
    pending_fixes = deque()
    unaligned_fixes = []                     # fix stamps that could never be compared with truth
    truth_lock = threading.Lock()

    def touch(name, t):
        stats = topic_stats[name]
        stats["count"] += 1
        stats["first"] = t if stats["first"] is None else stats["first"]
        stats["last"] = t

    def compare_estimate(x, y, truth):
        state["within_10m"] = state["within_10m"] and math.dist((x, y), truth) <= 10.0
        state["sanity_seen"] = True

    def check_fix(t, samples):
        truth = position_at_timestamp(t, samples)
        if truth is None:
            unaligned_fixes.append(t)
        elif dropout_zone_at(truth, zones):
            state["fix_inside"] += 1

    def covariance_of(message):
        return {"position_covariance": list(message.position_covariance),
                "position_covariance_type": int(message.position_covariance_type)}

    def on_raw(message):
        touch("gnss_raw", _stamp(message.header))
        state["raw_covariance"] = state["raw_covariance"] or covariance_of(message)

    def on_fix(message):
        t = _stamp(message.header)
        touch("gnss_fix", t)
        gnss_stamps["/gnss/fix"].append(t)
        state["forwarded_covariance"] = state["forwarded_covariance"] or covariance_of(message)
        with truth_lock:
            if not recent_truth or t > recent_truth[-1]["t"]:
                pending_fixes.append(t)
            else:
                check_fix(t, list(recent_truth))

    def on_navsat_odometry(message):
        t = _stamp(message.header)
        touch("navsat_output", t)
        gnss_stamps["/odometry/gps"].append(t)

    def on_estimate(message):
        t = _stamp(message.header)
        touch("estimate", t)
        x, y = message.pose.pose.position.x, message.pose.pose.position.y
        finite = math.isfinite(x) and math.isfinite(y)
        state["estimate_finite"] = state["estimate_finite"] and finite
        state["estimate_seen"] = True
        if state["status"].get("passed", 0) > 0:
            with truth_lock:
                truth = position_at_timestamp(t, list(recent_truth))
                if truth is None:
                    pending_estimates.append((t, x, y))
            if truth is not None:
                compare_estimate(x, y, truth)
        if estimate_samples is not None and finite:
            estimate_samples.append({"t": t, "x": x, "y": y})

    def on_status(message):
        try:
            state["status"] = json.loads(message.data)
        except json.JSONDecodeError:
            pass

    node.create_subscription(Clock, "/clock", lambda _message: None, 10)
    node.create_subscription(NavSatFix, "/gnss/raw", on_raw, qos_profile_sensor_data)
    node.create_subscription(NavSatFix, "/gnss/fix", on_fix, qos_profile_sensor_data)
    node.create_subscription(Odometry, "/wheel/odom",
                             lambda m: touch("wheel_odom", _stamp(m.header)), qos_profile_sensor_data)
    node.create_subscription(Imu, "/imu/data", lambda m: touch("imu", _stamp(m.header)), qos_profile_sensor_data)
    node.create_subscription(Odometry, "/odometry/map", on_estimate, qos_profile_sensor_data)
    node.create_subscription(Odometry, "/odometry/gps", on_navsat_odometry, qos_profile_sensor_data)
    node.create_subscription(String, "/gnss/dropout_status", on_status, 10)
    node.create_subscription(DiagnosticArray, "/diagnostics", lambda _message: None, 10)

    gz = GzNode()

    def on_pose(message):
        for pose in message.pose:
            if pose.name != "patrol_bot":
                continue
            stamp = pose.header.stamp if pose.HasField("header") else message.header.stamp
            t = stamp.sec + stamp.nsec * 1e-9
            state["truth"] = {"t": t, "x": pose.position.x, "y": pose.position.y,
                              "yaw": _yaw(pose.orientation)}
            sample = {"t": t, "x": pose.position.x, "y": pose.position.y}
            compared = []
            with truth_lock:
                recent_truth.append(sample)
                driving = state["drive_start"] is not None and state["drive_end"] is None
                if driving and (not zone_timeline or t - zone_timeline[-1][0] >= 0.1):
                    zone_timeline.append((t, dropout_zone_at((sample["x"], sample["y"]), zones) is not None))
                    if truth_samples is not None:
                        truth_samples.append(sample)
                samples = list(recent_truth)
                while pending_estimates and pending_estimates[0][0] <= t:
                    estimate_t, x, y = pending_estimates.popleft()
                    truth = position_at_timestamp(estimate_t, samples)
                    if truth is not None:
                        compared.append((x, y, truth))
                while pending_fixes and pending_fixes[0] <= t:
                    check_fix(pending_fixes.popleft(), samples)
            for x, y, truth in compared:
                compare_estimate(x, y, truth)
            return

    gz.subscribe(Pose_V, f'/world/{built.metadata["name"]}/dynamic_pose/info', on_pose)
    route = next(route["waypoints"] for route in built.metadata["planned_routes"] if route["name"] == "gnss_check")
    target_index = 1
    route_complete = False
    zones_visited = set()
    wiring_problems = ["node graph was not inspected"]
    wall_start = time.time()
    try:
        _verify_isolated_publishers(node, rclpy)
        while time.time() - wall_start <= WALL_TIME_CAP_S:
            rclpy.spin_once(node, timeout_sec=0.02)
            if launch.poll() is not None:
                break
            truth = state["truth"]
            if truth is None:
                continue
            if state["drive_start"] is None:
                state["drive_start"] = truth["t"]
            zone = dropout_zone_at((truth["x"], truth["y"]), zones)
            if zone:
                zones_visited.add(zone)
            if truth["t"] - state["drive_start"] > SIM_TIME_LIMIT_S:
                break
            tx, ty = route[target_index]
            if math.hypot(tx - truth["x"], ty - truth["y"]) <= WAYPOINT_TOLERANCE_M:
                if target_index == len(route) - 1:
                    route_complete = True
                    break
                target_index += 1
                tx, ty = route[target_index]
            desired = math.atan2(ty - truth["y"], tx - truth["x"])
            error = math.atan2(math.sin(desired - truth["yaw"]), math.cos(desired - truth["yaw"]))
            command = Twist()
            command.angular.z = max(-1.2, min(1.2, 1.8 * error))
            command.linear.x = DRIVE_SPEED_MPS * max(0.0, 1.0 - abs(error) / 0.8)
            publisher.publish(command)
        with truth_lock:
            state["drive_end"] = state["truth"]["t"] if state["truth"] else None
        publisher.publish(Twist())
        # Let late messages and the truth that brackets them arrive before judging.
        settle_until = time.monotonic() + SETTLE_WALL_S
        while time.monotonic() < settle_until and launch.poll() is None:
            rclpy.spin_once(node, timeout_sec=0.02)
        wiring_problems = _wiring_problems(node)
    finally:
        publisher.publish(Twist())
        stop_process_group(launch)
        launch_log.close()
        node.destroy_node()
        rclpy.shutdown()

    start, end = state["drive_start"], state["drive_end"]
    with truth_lock:
        unchecked = [t for t in [*unaligned_fixes, *pending_fixes]
                     if start is not None and end is not None and start <= t <= end]
    status = state["status"]
    result = {
        "topics": {name: {"count": values["count"], "rate_hz": round(_rate(values), 2)}
                   for name, values in topic_stats.items()},
        "dropout": {key: status.get(key, 0) for key in ("passed", "withheld", "startup")},
        "fixes_passed_inside_zones": state["fix_inside"],
        "fixes_not_checked": len(unchecked),
        "zones_visited": sorted(zones_visited),
        "route_completed": route_complete,
        "estimate_finite": state["estimate_finite"] and state["estimate_seen"],
        "estimate_stayed_within_10m_of_truth": state["within_10m"] and state["sanity_seen"],
        "raw_covariance": state["raw_covariance"],
        "forwarded_covariance": state["forwarded_covariance"],
    }
    problems = []
    missing = [name for name, stats in topic_stats.items() if stats["count"] == 0]
    if missing:
        problems.append("topics did not publish: " + ", ".join(missing))
    if not route_complete:
        problems.append("fixed route did not complete")
    if len(zones_visited) < 2:
        problems.append("fixed route did not enter at least two dropout zones")
    if status.get("withheld", 0) - status.get("startup", 0) <= 0 or status.get("passed", 0) <= 0:
        problems.append("dropout gate did not both withhold fixes in a zone and pass fixes")
    if state["fix_inside"]:
        problems.append("filtered GNSS fixes were observed inside a dropout zone")
    if unchecked:
        problems.append(f"{len(unchecked)} forwarded fixes could not be checked against the dropout zones")
    for topic, stamps in gnss_stamps.items():
        problems.extend(gnss_outage_failures(topic, stamps, zone_timeline))
    forwarded = state["forwarded_covariance"]
    if (forwarded is None or forwarded["position_covariance_type"] != 2
            or forwarded["position_covariance"][0] != 1.0 or forwarded["position_covariance"][4] != 1.0):
        problems.append("forwarded GNSS covariance did not contain configured 1 m horizontal variance")
    if not result["estimate_finite"]:
        problems.append("map estimate was absent or non-finite")
    if not result["estimate_stayed_within_10m_of_truth"]:
        problems.append("estimate did not stay within 10 m of truth")
    result["problems"] = problems + wiring_problems
    if keep_samples:
        truth_samples = route_window(truth_samples, start or 0.0, end or 0.0)
        estimate_samples = route_window(estimate_samples, start or 0.0, end or 0.0, margin_s=1.0)
    return result, truth_samples, estimate_samples, zones


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="plumbing only; never reports or saves truth-error statistics")
    parser.add_argument("--owner-approved", action="store_true",
                        help="required for scored mode after the owner approves proposed limits")
    parser.add_argument("--run-root", type=Path,
                        default=ROOT / "outputs/campus" / f'check-gnss-{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}',
                        help="new run folder")
    args = parser.parse_args()
    if not args.smoke and not args.owner_approved:
        print("check-gnss: scored mode refused; proposed limits require owner approval (--owner-approved)")
        return 2

    try:
        result, truth, estimate, zones = run_route(args.run_root, keep_samples=not args.smoke)
    except PublisherIsolationError as exc:
        print(f"check-gnss: refused: {exc}")
        return 2
    if args.smoke:
        for key, value in result.items():
            if key != "problems":
                print(f"check-gnss smoke: {key} {json.dumps(value, sort_keys=True)}")
        for problem in result["problems"]:
            print("FAIL:", problem)
        print(f'check-gnss smoke: {"ok" if not result["problems"] else "failed"}; folder {args.run_root}')
        return 0 if not result["problems"] else 1

    verdict = include_run_problems(score_run(truth, estimate, zones), result["problems"])
    mutant = score_run(truth, mutant_offset_estimates(estimate, 5.0), zones)
    if mutant["pass"]:
        verdict["failures"].append("5 m offset negative control unexpectedly passed")
        verdict["pass"] = False
    print("check-gnss scored: PROPOSED limits " + json.dumps(PROPOSED_LIMITS, sort_keys=True))
    print("check-gnss scored: normal " + json.dumps(verdict, sort_keys=True))
    print("check-gnss scored: negative_control " + json.dumps(mutant, sort_keys=True))
    return 0 if verdict["pass"] and not mutant["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
