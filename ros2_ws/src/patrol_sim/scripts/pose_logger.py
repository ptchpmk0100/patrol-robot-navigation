#!/usr/bin/env python3
"""Stack-side pose logger for mapping runs (ticket 47): writes the chain of transforms the stack believes, so a jump of the map-frame pose can be
split into a SLAM correction (map -> odom) and odometry (odom -> base_link, and the raw wheel odometry that feeds the EKF).
It listens only; it is part of the stack, not of the evaluator.

One JSON line per period (default 0.2 s of the node clock): "t" clock seconds, "wall" unix time (join key to run_record.jsonl: header wall_start + row wall),
"map_odom", "odom_base", "map_base" as [x, y, yaw] or null when the transform is not available yet, "wheel" = latest /odom message as
[x, y, yaw, vx, wz] or null. usage: pose_logger.py --out FILE [--period 0.2] (run with use_sim_time:=true in the simulator)
"""
import argparse, json, math, sys, time

import rclpy
import tf2_ros
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--period", type=float, default=0.2)
args = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Logger(Node):
    def __init__(self):
        super().__init__("pose_logger")
        self.f = open(args.out, "x")
        self.tfbuf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfbuf, self)
        self.wheel = None
        self.create_subscription(Odometry, "/odom", self.on_odom, QoSProfile(depth=10))
        self.create_timer(args.period, self.tick)

    def on_odom(self, m):
        p, v = m.pose.pose, m.twist.twist
        self.wheel = [p.position.x, p.position.y, yaw_of(p.orientation), v.linear.x, v.angular.z]

    def lookup(self, parent, child):
        try:
            tr = self.tfbuf.lookup_transform(parent, child, rclpy.time.Time()).transform      # latest available
            return [tr.translation.x, tr.translation.y, yaw_of(tr.rotation)]
        except Exception:                           # noqa: BLE001 - the row is still useful without this link
            return None

    def tick(self):
        row = {"t": round(self.get_clock().now().nanoseconds * 1e-9, 3), "wall": round(time.time(), 3),
               "map_odom": self.lookup("map", "odom"), "odom_base": self.lookup("odom", "base_link"),
               "map_base": self.lookup("map", "base_link"), "wheel": self.wheel}
        self.f.write(json.dumps(row) + "\n")
        self.f.flush()


def main():
    rclpy.init(args=sys.argv)
    rclpy.spin(Logger())


main()
