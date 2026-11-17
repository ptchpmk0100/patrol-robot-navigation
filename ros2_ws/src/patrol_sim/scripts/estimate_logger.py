#!/usr/bin/env python3
"""Stack-side estimate logger (ticket 20): writes the localization estimate the stack believes, for the evaluator to compare
with the simulator's ground truth. It is part of the navigation stack, not of the evaluator.

One JSON line per AMCL pose message: sim time, map-frame pose x y yaw, the 3x3 covariance (x, y, yaw), and the odometry pose
(odom -> base_link from the EKF) at the same stamp. usage: estimate_logger.py --out FILE (run with use_sim_time:=true)
"""
import argparse, json, math, sys

import rclpy
import tf2_ros
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node
from rclpy.qos import QoSProfile

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Logger(Node):
    def __init__(self):
        super().__init__("estimate_logger")
        self.f = open(args.out, "x")
        self.tfbuf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfbuf, self)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self.on_pose, QoSProfile(depth=50))

    def on_pose(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p, c = m.pose.pose, m.pose.covariance
        row = {"t": round(t, 6), "x": p.position.x, "y": p.position.y, "yaw": yaw_of(p.orientation),
               "cov": [c[0], c[1], c[5], c[6], c[7], c[11], c[30], c[31], c[35]]}   # xx xy xyaw yx yy yyaw yawx yawy yawyaw
        try:
            o = self.tfbuf.lookup_transform("odom", "base_link", rclpy.time.Time.from_msg(m.header.stamp)).transform
            row["odom"] = [o.translation.x, o.translation.y, yaw_of(o.rotation)]
        except Exception:                                   # noqa: BLE001 - the row is still useful without the odometry pose
            row["odom"] = None
        self.f.write(json.dumps(row) + "\n")
        self.f.flush()


def main():
    rclpy.init(args=sys.argv)
    rclpy.spin(Logger())


main()
