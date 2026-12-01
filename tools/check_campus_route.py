#!/usr/bin/env python3
"""Drive the campus GPS routes with Nav2 and judge them from the simulator's poses and contacts.

Each route starts at its entrance (the filters are told that start pose) and is
sent to Nav2 as latitude/longitude waypoints. Pass rules: see patrol_worlds.campus_nav.
Simulator truth reaches only this check, never the robot's stack.
Before driving, the planner is asked for a path whose straight line crosses the
pond; that probe is the evidence that the keep-out filter acts, because the three
routes never come near a keep-out.
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import check_gnss  # noqa: E402  (isolated ROS environment and process-group teardown)
from patrol_worlds import campus, campus_nav  # noqa: E402

SIM_TIME_LIMIT_S = 240.0
WALL_TIME_CAP_S = 420.0
NAV_READY_WALL_S = 90.0


def start_layout(name):
    """The campus layout with the robot spawned at the route's first entrance, facing the route."""
    layout = campus.load_layout()
    (x0, y0), (x1, y1) = campus_nav.route_points(layout, name)[:2]
    layout["robot_spawn"] = [x0, y0, math.atan2(y1 - y0, x1 - x0)]
    return layout


def read_record(path):
    """Robot poses and contact rows from the gz-side recorder; a cut-off line or missing end row is incomplete."""
    record = {"complete": False, "poses": [], "contacts": []}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row["type"] == "harness":
            record["complete"] = not row.get("aborted", False)
        elif row["type"] == "pose" and "patrol_bot" in row["poses"]:
            x, y, _z, qx, qy, qz, qw = row["poses"]["patrol_bot"]
            yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            record["poses"].append({"t": row["t"], "x": x, "y": y, "z": _z, "yaw": yaw})
        elif row["type"] == "contact":
            record["contacts"].append(row)
    return record


def _probe_keepout(node, rclpy, layout):
    """Ask the planner to get from one side of the pond to the other."""
    from nav2_msgs.action import ComputePathToPose
    from rclpy.action import ActionClient

    client = ActionClient(node, ComputePathToPose, "/compute_path_to_pose")
    if not client.wait_for_server(timeout_sec=20.0):
        return ["planner action is not available for the keep-out probe"]
    goal = ComputePathToPose.Goal(use_start=True, planner_id="GridBased")
    for pose, (x, y) in zip((goal.start, goal.goal), campus_nav.PROBE_ENDS):
        pose.header.frame_id = "map"
        pose.pose.position.x, pose.pose.position.y, pose.pose.orientation.w = x, y, 1.0
    send = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, send, timeout_sec=20.0)
    if not send.done() or not send.result().accepted:
        return ["keep-out probe was not accepted"]
    result = send.result().get_result_async()
    rclpy.spin_until_future_complete(node, result, timeout_sec=20.0)
    if not result.done():
        return ["keep-out probe timed out"]
    path = [(p.pose.position.x, p.pose.position.y) for p in result.result().result.path.poses]
    return campus_nav.probe_path_problems(layout, path)


def _other_stack_problems(node):
    """Refuse to drive if a second stack is publishing on this ROS domain."""
    expected = {"/cmd_vel": 1, "/odometry/map": 1, "/odometry/local": 1, "/clock": 1}
    actual = {topic: len(node.get_publishers_info_by_topic(topic)) for topic in expected}
    return check_gnss.publisher_count_problems(actual, expected)


def _send_route(layout, waypoints, log, probe_keepout=True, watch=None, sim_limit_s=SIM_TIME_LIMIT_S):
    """Probe the keep-out filter, then send the waypoints; return (succeeded, detail, probe problems)."""
    import rclpy
    from action_msgs.msg import GoalStatus
    from geographic_msgs.msg import GeoPose
    from lifecycle_msgs.srv import GetState
    from nav2_msgs.action import FollowGPSWaypoints
    from rclpy.action import ActionClient
    from rclpy.parameter import Parameter
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("check_campus_route", parameter_overrides=[Parameter("use_sim_time", value=True)])
    try:
        state = node.create_client(GetState, "/bt_navigator/get_state")
        deadline = time.monotonic() + NAV_READY_WALL_S
        while time.monotonic() < deadline:
            if state.wait_for_service(timeout_sec=0.5):
                future = state.call_async(GetState.Request())
                rclpy.spin_until_future_complete(node, future, timeout_sec=5.0)
                if future.done() and future.result().current_state.label == "active":
                    break
            time.sleep(0.5)
        else:
            return False, "Nav2 did not become active", ["keep-out probe did not run"]
        others = _other_stack_problems(node)
        if others:
            return False, "another stack is on this ROS domain: " + "; ".join(others), ["keep-out probe did not run"]
        probe = _probe_keepout(node, rclpy, layout) if probe_keepout else []
        if watch is not None:
            watch(node)
        client = ActionClient(node, FollowGPSWaypoints, "/follow_gps_waypoints")
        if not client.wait_for_server(timeout_sec=20.0):
            return False, "GPS waypoint action is not available", probe
        goal = FollowGPSWaypoints.Goal()
        for x, y in waypoints:
            pose = GeoPose()
            pose.position.latitude, pose.position.longitude = campus_nav.world_to_geodetic(
                x, y, layout["spherical_coordinates"])
            pose.orientation.w = 1.0
            goal.gps_poses.append(pose)
        print("GPS waypoints " + json.dumps(
            [[p.position.latitude, p.position.longitude] for p in goal.gps_poses]), file=log, flush=True)
        send = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, send, timeout_sec=20.0)
        if not send.done() or not send.result().accepted:
            return False, "GPS waypoint goal was not accepted", probe
        result = send.result().get_result_async()
        wall_end = time.monotonic() + WALL_TIME_CAP_S
        sim_start = None
        while not result.done():
            rclpy.spin_once(node, timeout_sec=0.1)
            now = node.get_clock().now().nanoseconds * 1e-9
            sim_start = now if sim_start is None and now > 0 else sim_start
            if time.monotonic() > wall_end or (sim_start is not None and now - sim_start > sim_limit_s):
                return False, "route timed out", probe
        outcome = result.result()
        missed = len(outcome.result.missed_waypoints)
        done = outcome.status == GoalStatus.STATUS_SUCCEEDED and missed == 0
        detail = f"action status {outcome.status}, missed waypoints {missed}, error {outcome.result.error_code}"
        return done, detail, probe
    finally:
        node.destroy_node()
        rclpy.shutdown()


def drive(run_dir, layout, waypoints, static, launch_args=(), extra_models="", scenario=None, scenario_out=None,
          **options):
    """One simulator drive: return (succeeded, detail, probe problems, record).

    ``extra_models`` is SDF added to the world; ``scenario`` is moved by the harness-side scenario driver,
    which writes what it did to ``scenario_out``.
    """
    run_dir.mkdir(parents=True)
    layout_path = run_dir / "layout.json"
    layout_path.write_text(json.dumps(layout))
    built = campus.build_world(layout)
    world_path = run_dir / "world.sdf"
    world_path.write_text(built.sdf.replace("  </world>", extra_models + "  </world>"))
    map_yaml = static.write(run_dir, "map")
    mask_yaml = campus_nav.keepout_grid(layout).write(run_dir, "mask")
    record_path = run_dir / "run_record.jsonl"
    env = dict(os.environ)
    log = open(run_dir / "launch.log", "w")
    recorder = subprocess.Popen(
        ["python3", str(ROOT / "ros2_ws/src/patrol_sim/scripts/recorder.py"), "--world", built.metadata["name"],
         "--out", str(record_path)], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    check_gnss.active.append(recorder)
    helpers = [recorder]
    if scenario is not None:
        scenario_path = run_dir / "scenario.json"
        scenario_path.write_text(json.dumps(scenario))
        helpers.append(subprocess.Popen(
            ["python3", str(ROOT / "ros2_ws/src/patrol_sim/scripts/scenario_driver.py"), "--scenario",
             str(scenario_path), "--out", str(scenario_out), "--request-process"],
            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        check_gnss.active.append(helpers[-1])
    launch = subprocess.Popen(
        ["ros2", "launch", "patrol_sim", "campus_route.launch.py", f"world:={world_path}",
         f"layout:={layout_path}", f"map:={map_yaml}", f"mask:={mask_yaml}", *launch_args],
        env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    check_gnss.active.append(launch)
    try:
        succeeded, detail, probe = _send_route(layout, waypoints, log, **options)
    finally:
        for process in (launch, *helpers):
            check_gnss.stop_process_group(process)
            if process in check_gnss.active:          # a signal handler may already have emptied the list
                check_gnss.active.remove(process)
        log.close()
    return succeeded, detail, probe, read_record(record_path)


def run_route(name, run_dir):
    layout = start_layout(name)
    points = campus_nav.route_points(layout, name)
    succeeded, detail, probe, record = drive(run_dir, layout, points[1:], campus_nav.static_grid(layout))
    poses = record["poses"]
    collisions, partners = campus_nav.count_collisions(record["contacts"])
    verdict = campus_nav.judge_route(layout, name, poses, collisions, partners)
    verdict["failures"].extend([*campus_nav.record_problems(points[0], record), *probe])
    if not succeeded:
        verdict["failures"].append("navigation did not finish: " + detail)
    verdict["pass"] = not verdict["failures"]
    sim_s = poses[-1]["t"] - poses[0]["t"] if len(poses) > 1 else None
    return {"route": name, **verdict, "detail": detail, "sim_s": sim_s, "collisions": collisions,
            "off_paving_fraction": round(campus_nav.off_paving_fraction(layout, poses[::10]), 3),
            "run_dir": str(run_dir)}


def prepare_environment(run_root):
    """Isolate this check's ROS domain and Gazebo partition, and clean up on signals."""
    run_root.mkdir(parents=True, exist_ok=False)
    os.environ.update(check_gnss.ros_environment_for_run(os.getpid(), run_root))
    os.environ["GZ_PARTITION"] = f"campus-route-{os.getpid()}"
    os.environ["GZ_SIM_RESOURCE_PATH"] = str(ROOT / "ros2_ws/src/patrol_sim/models")
    signal.signal(signal.SIGINT, check_gnss._handle_shutdown_signal)
    signal.signal(signal.SIGTERM, check_gnss._handle_shutdown_signal)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-root", type=Path,
                        default=ROOT / "outputs/campus" / f'route-{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}')
    parser.add_argument("--route", choices=sorted(campus_nav.ROUTES), action="append", help="default: all routes")
    args = parser.parse_args()
    prepare_environment(args.run_root)

    results = []
    for name in args.route or sorted(campus_nav.ROUTES):
        results.append(run_route(name, args.run_root / name))
        print("check-campus-route: " + json.dumps(results[-1], sort_keys=True), flush=True)
    (args.run_root / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    failed = [r["route"] for r in results if not r["pass"]]
    print(f"check-campus-route: {'ok' if not failed else 'FAIL ' + ', '.join(failed)} "
          f"(entrance radius {campus_nav.ENTRANCE_RADIUS_M} m is proposed, not owner-approved); folder {args.run_root}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
