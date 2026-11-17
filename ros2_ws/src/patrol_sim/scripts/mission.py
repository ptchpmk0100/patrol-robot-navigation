#!/usr/bin/env python3
"""Mission runner (part of the navigation stack, on simulated time): sends the checkpoints and the dock to Nav2.

The mission clock starts only after /clock, /odom and /scan are flowing and bt_navigator is active. The runner writes
stack_log.json next to the run record (never into it): clock/odometry arrival times, mission start time, result.
usage: mission.py --mission SPEC.json --out STACK_LOG.json  (run with --ros-args -p use_sim_time:=true)
"""
import argparse, json, math, os, sys, time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from lifecycle_msgs.srv import GetState
from nav2_msgs.srv import ManageLifecycleNodes
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

ap = argparse.ArgumentParser()
ap.add_argument("--mission", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--hold-file", help="optional: after Nav2 is active, wait (wall clock, at most 120 s) until this file exists "
                                    "before starting the mission clock; the harness uses it to inspect the idle stack")
ap.add_argument("--managed", help="comma list of the lifecycle nodes to wait for (default: the Nav2 navigation set)")
ap.add_argument("--save-map", help="optional: when the mission has ended, save the current /map to PREFIX.pgm and PREFIX.yaml (mapping runs)")
args = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
spec = json.load(open(args.mission))
log = {}


def flush():
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(log, f, indent=1)
    os.replace(tmp, args.out)


def pose(nav, xy, yaw=0.0):
    p = PoseStamped()
    p.header.frame_id = "map"
    p.header.stamp = nav.get_clock().now().to_msg()
    p.pose.position.x, p.pose.position.y = float(xy[0]), float(xy[1])
    p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return p


def now_s(nav):
    return nav.get_clock().now().nanoseconds * 1e-9


MANAGED = ["map_server", "planner_server", "controller_server", "behavior_server", "velocity_smoother",
           "collision_monitor", "waypoint_follower", "bt_navigator"]
if args.managed:
    MANAGED = args.managed.split(",")
STARTUP_WALL_S = 90.0
RESEND_S = 8.0           # resend STARTUP if the first node is still unconfigured this long after a send
STALL_S = 25.0           # no state change in any managed node for this long: reset and start again
MAX_RESETS = 2


def start_nav2(nav, log):
    """Start the Nav2 lifecycle nodes once the simulator side is up, bounded by STARTUP_WALL_S of wall time.

    Two things were seen when everything started together with the simulator: the lifecycle manager's STARTUP request
    was lost although wait_for_service had returned (discovery race under load), and a response from a node was dropped so
    the manager waited forever. So: send STARTUP only when every managed node is discovered, resend while the first
    node is still unconfigured, and on a stall reset and start again. The attempts are recorded in the stack log.
    Returns None on success or a reason string. The Nav2 start is a harness step, not part of the mission clock."""
    t0 = time.time()
    clients = {}

    def label(name):
        cli = clients.setdefault(name, nav.create_client(GetState, f"/{name}/get_state"))
        if not cli.wait_for_service(timeout_sec=0.5):
            return None
        f = cli.call_async(GetState.Request())
        rclpy.spin_until_future_complete(nav, f, timeout_sec=2.0)
        return f.result().current_state.label if f.done() and f.result() is not None else None

    while time.time() - t0 < STARTUP_WALL_S:
        svcs = {n for n, _ in nav.get_service_names_and_types()}
        if "/lifecycle_manager_navigation/manage_nodes" in svcs and all(f"/{n}/change_state" in svcs for n in MANAGED):
            break
        rclpy.spin_once(nav, timeout_sec=0.2)
    else:
        return "managed nodes not discovered"
    mgr = nav.create_client(ManageLifecycleNodes, "/lifecycle_manager_navigation/manage_nodes")
    if not mgr.wait_for_service(timeout_sec=10.0):
        return "lifecycle manager service unavailable"

    def send(cmd):
        req = ManageLifecycleNodes.Request()
        req.command = cmd
        log["startup_sends"] = log.get("startup_sends", 0) + 1
        return mgr.call_async(req)

    send(ManageLifecycleNodes.Request.STARTUP)
    last_send, last_change, last_states, resets = time.time(), time.time(), None, 0
    while time.time() - t0 < STARTUP_WALL_S:
        states = tuple(label(n) for n in MANAGED)
        if states[-1] == "active" and all(x == "active" for x in states):
            return None
        if states != last_states:
            last_states, last_change = states, time.time()
        if states[0] == "unconfigured" and time.time() - last_send > RESEND_S:
            send(ManageLifecycleNodes.Request.STARTUP)           # the request never arrived
            last_send = time.time()
        elif time.time() - last_change > STALL_S and resets < MAX_RESETS:
            resets += 1
            log["startup_resets"] = resets
            send(ManageLifecycleNodes.Request.RESET)
            time.sleep(3.0)
            send(ManageLifecycleNodes.Request.STARTUP)
            last_send = last_change = time.time()
        rclpy.spin_once(nav, timeout_sec=0.5)
    return f"Nav2 not active after {STARTUP_WALL_S:.0f} s (states {last_states})"


def main():
    rclpy.init(args=sys.argv)
    nav = BasicNavigator()
    seen = {"odom": None, "scan": None}
    nav.create_subscription(Odometry, "/odom", lambda m: seen.__setitem__("odom", seen["odom"] or now_s(nav)), qos_profile_sensor_data)
    nav.create_subscription(LaserScan, "/scan", lambda m: seen.__setitem__("scan", seen["scan"] or now_s(nav)), qos_profile_sensor_data)
    wall0 = time.time()
    clock_first = None
    while rclpy.ok() and not (clock_first and seen["odom"] and seen["scan"]):
        rclpy.spin_once(nav, timeout_sec=0.1)
        if clock_first is None and now_s(nav) > 0:
            clock_first = now_s(nav)                 # first time the simulated clock was usable
        if time.time() - wall0 > 120:
            log.update(result="startup_timeout", clock_ok=now_s(nav) > 0, odom_ok=bool(seen["odom"]), scan_ok=bool(seen["scan"]))
            flush()
            sys.exit(2)
    log.update(clock_first_sim_t=clock_first, odom_first_sim_t=seen["odom"], scan_first_sim_t=seen["scan"])
    why = start_nav2(nav, log)
    if why:
        log.update(result="nav2_startup_failed", reason=why, startup_wall_s=round(time.time() - wall0, 2))
        flush()
        sys.exit(2)
    log["nav2_ready_sim_t"] = now_s(nav)
    flush()
    if args.hold_file:
        hold0 = time.time()
        while not os.path.exists(args.hold_file) and time.time() - hold0 < 120:
            rclpy.spin_once(nav, timeout_sec=0.1)
        log["held_wall_s"] = round(time.time() - hold0, 2)
    t_start = now_s(nav)
    log.update(mission_start_sim_t=t_start, startup_wall_s=round(time.time() - wall0, 2), seed=spec["seed"],
               checkpoints=[c["id"] for c in spec["checkpoints"]])
    flush()

    goals = [pose(nav, c["position"]) for c in spec["checkpoints"]] + [pose(nav, spec["dock"]["position"])]
    nav.followWaypoints(goals)
    result = None
    while not nav.isTaskComplete():
        rclpy.spin_once(nav, timeout_sec=0.2)
        if now_s(nav) - t_start > spec["time_limit_s"]:
            nav.cancelTask()
            log["result"] = "time_limit"
            break
    if "result" not in log:
        result = nav.getResult()
        log["result"] = str(result)
        try:                                       # the follower reports SUCCEEDED even when it skipped waypoints
            log["missed_waypoints"] = [m.index for m in nav.result_future.result().result.missed_waypoints]
        except Exception as e:                     # noqa: BLE001 - informational; the evaluator is the judge
            log["missed_waypoints"] = f"unreadable: {e}"
    log["mission_end_sim_t"] = now_s(nav)
    flush()
    if args.save_map:
        import subprocess
        for _ in range(30):                      # let the mapper integrate the last scans
            rclpy.spin_once(nav, timeout_sec=0.1)
        r = subprocess.run(["ros2", "run", "nav2_map_server", "map_saver_cli", "-f", args.save_map, "--ros-args", "-p", "use_sim_time:=true",
                            "-p", "save_map_timeout:=15.0", "-p", "free_thresh_default:=0.25", "-p", "occupied_thresh_default:=0.65"],
                           capture_output=True, text=True, timeout=60)
        log.update(map_saver_exit=r.returncode, map_saver_tail=(r.stdout + r.stderr)[-300:])
        flush()
    nav.destroy_node()
    rclpy.shutdown()
    missed = log.get("missed_waypoints")
    sys.exit(0 if result == TaskResult.SUCCEEDED and missed == [] else 1)


main()
