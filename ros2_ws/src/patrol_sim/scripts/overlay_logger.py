#!/usr/bin/env python3
"""Overlay logger (demo video): writes the LiDAR scan and the planned path of the Nav2 stack to a JSONL file, with simulation time, so the
demo video can draw them. Harness side: it only listens, never publishes, and is not part of the stack under test.
usage: overlay_logger.py --out overlay.jsonl --ros-args -p use_sim_time:=true
"""
import argparse, json, math

import rclpy
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan


class Logger(Node):
    def __init__(self, out):
        super().__init__("overlay_logger")
        self.f = open(out, "w")
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos)
        self.create_subscription(Path, "/plan", self.on_plan, qos)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_scan(self, m):
        r = [round(x, 2) if math.isfinite(x) else -1.0 for x in m.ranges]
        self.f.write(json.dumps({"k": "scan", "t": round(self.now(), 3), "a0": m.angle_min, "da": m.angle_increment, "r": r}) + "\n")

    def on_plan(self, m):
        pts = [[round(p.pose.position.x, 3), round(p.pose.position.y, 3)] for p in m.poses[::4]]
        if m.poses:
            pts.append([round(m.poses[-1].pose.position.x, 3), round(m.poses[-1].pose.position.y, 3)])
        self.f.write(json.dumps({"k": "plan", "t": round(self.now(), 3), "frame": m.header.frame_id, "pts": pts}) + "\n")
        self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Logger(args.out)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.f.close()


if __name__ == "__main__":
    main()
