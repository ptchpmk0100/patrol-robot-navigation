#!/usr/bin/env python3
"""Drive a scripted route open-loop-ish (waypoints in the world frame, odometry feedback) and save the map at the end.

Used for the mapping run of ticket 19: the robot has to cover the world while slam_toolbox builds a map. It does not use Nav2.
The world pose is start_pose + odometry (Gazebo's odometry starts at zero at the spawn pose; the start yaw is 0 in generated worlds).
usage: scripted_route.py --route ROUTE.json --start X Y YAW --out DONE.json --map-prefix PATH  (run with use_sim_time:=true)
Waits until /clock, /odom, /scan flow and the transform map -> odom exists (slam_toolbox is up) before moving.
"""
import argparse, json, math, os, subprocess, sys, time

import rclpy
import tf2_ros
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

ap = argparse.ArgumentParser()
ap.add_argument("--route", required=True)
ap.add_argument("--start", nargs=3, type=float, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--map-prefix", required=True)
ap.add_argument("--vmax", type=float, default=0.4)
ap.add_argument("--wmax", type=float, default=0.9)
ap.add_argument("--lookahead", type=float, default=0.4)
ap.add_argument("--sim-limit-s", type=float, default=1500.0)
args = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
route = json.load(open(args.route))
log = {}


def flush():
    tmp = args.out + ".tmp"
    json.dump(log, open(tmp, "w"), indent=1)
    os.replace(tmp, args.out)


class Driver(Node):
    def __init__(self):
        super().__init__("scripted_route")
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 20)
        self.create_subscription(LaserScan, "/scan", lambda m: setattr(self, "scan_seen", True), qos_profile_sensor_data)
        self.tfbuf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfbuf, self)
        self.pose = None
        self.scan_seen = False

    def on_odom(self, m):
        x0, y0, yaw0 = args.start
        p = m.pose.pose
        qz, qw = p.orientation.z, p.orientation.w
        yaw = 2 * math.atan2(qz, qw)
        c, s = math.cos(yaw0), math.sin(yaw0)
        self.pose = (x0 + c * p.position.x - s * p.position.y, y0 + s * p.position.x + c * p.position.y, yaw + yaw0)

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def send(self, v, w):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.cmd.publish(t)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def main():
    rclpy.init(args=sys.argv)
    n = Driver()
    wall0 = time.time()
    while rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.1)
        up = n.now_s() > 0 and n.pose is not None and n.scan_seen and n.tfbuf.can_transform("map", "odom", rclpy.time.Time())
        if up:
            break
        if time.time() - wall0 > 150:
            log.update(result="startup_timeout", clock=n.now_s() > 0, odom=n.pose is not None, scan=n.scan_seen)
            flush()
            sys.exit(2)
    for _ in range(30):                      # let the mapper take a few scans while the robot is still
        rclpy.spin_once(n, timeout_sec=0.1)
    t0 = n.now_s()
    log.update(start_sim_t=t0, waypoints=len(route))
    idx, last_progress, last_idx, backups = 0, n.now_s(), 0, 0
    result = "done"
    while rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.02)
        if n.pose is None:
            continue
        x, y, yaw = n.pose
        # advance past waypoints we are close to, then aim at the first one at least `lookahead` ahead
        while idx < len(route) - 1 and math.dist((x, y), route[idx]) < 0.25:
            idx += 1
        if idx == len(route) - 1 and math.dist((x, y), route[idx]) < 0.25:
            break
        j = idx
        while j < len(route) - 1 and math.dist((x, y), route[j]) < args.lookahead:
            j += 1
        err = wrap(math.atan2(route[j][1] - y, route[j][0] - x) - yaw)
        if abs(err) > 0.5:
            n.send(0.0, math.copysign(args.wmax, err))                   # turn in place
        else:
            n.send(args.vmax * max(0.2, math.cos(err)), max(-args.wmax, min(args.wmax, 2.0 * err)))
        if idx != last_idx:
            last_idx, last_progress = idx, n.now_s()
        if n.now_s() - last_progress > 15.0:
            backups += 1
            log["backups"] = backups
            if backups > 4:
                result = "stuck"
                break
            t_b = n.now_s()
            while n.now_s() - t_b < 3.0:               # back out of whatever the robot is pressed against, then aim again
                n.send(-0.25, 0.0)
                rclpy.spin_once(n, timeout_sec=0.05)
            n.send(0.0, 0.0)
            last_progress = n.now_s()
        if n.now_s() - t0 > args.sim_limit_s:
            result = "time_limit"
            break
    n.send(0.0, 0.0)
    for _ in range(50):                      # settle, let the mapper integrate the last scans
        rclpy.spin_once(n, timeout_sec=0.1)
    log.update(result=result, end_sim_t=n.now_s(), waypoint_index=idx)
    flush()
    r = subprocess.run(["ros2", "run", "nav2_map_server", "map_saver_cli", "-f", args.map_prefix, "--ros-args", "-p", "use_sim_time:=true",
                        "-p", "save_map_timeout:=15.0", "-p", "free_thresh_default:=0.25", "-p", "occupied_thresh_default:=0.65"],
                       capture_output=True, text=True, timeout=60)
    log.update(map_saver_exit=r.returncode, map_saver_tail=(r.stdout + r.stderr)[-400:])
    flush()
    n.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if result == "done" and r.returncode == 0 else 1)


main()
