#!/usr/bin/env python3
"""Fault-injection proxy (ticket 22): sits between the simulator bridge and the navigation stack and degrades the sensor streams.

Reads /scan_raw, /odom_raw, /imu_raw (from the bridge and pointcloud_to_laserscan, renamed in fault runs) and republishes /scan, /odom,
/imu with the faults of the fault script applied. Times are simulation seconds (use_sim_time). The ground-truth recorder listens to
Gazebo only, so it is never affected.
Fault script: JSON list of objects
  {"type": "lidar_dropout", "t0": 30, "duration": 8}                         no scan messages in the window
  {"type": "odom_slip", "t0": 20, "duration": 60, "scale": 0.15}             odometry velocity over-reports by 15 % (wheel slip)
  {"type": "imu_noise", "t0": 0, "duration": 600, "sigma": 0.05, "bias": 0.02}   extra gyro noise and bias on yaw rate (rad/s)
  {"type": "blind", "t0": 0, "duration": 1e9}                                scans report no obstacle at all (the broken-stack mutant)
usage: fault_proxy.py --faults FILE  (run with use_sim_time:=true)
"""
import argparse, json, math, random, sys

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, LaserScan

ap = argparse.ArgumentParser()
ap.add_argument("--faults", required=True)
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
FAULTS = json.load(open(args.faults))


class Proxy(Node):
    def __init__(self):
        super().__init__("fault_proxy")
        self.rng = random.Random(args.seed)
        self.pub_scan = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        self.pub_odom = self.create_publisher(Odometry, "/odom", 50)
        self.pub_imu = self.create_publisher(Imu, "/imu", qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan_raw", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom_raw", self.on_odom, 50)
        self.create_subscription(Imu, "/imu_raw", self.on_imu, qos_profile_sensor_data)
        self.log = {"dropped_scans": 0, "slipped_odom": 0, "noisy_imu": 0, "blind_scans": 0}

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def active(self, kind):
        t = self.now()
        return [f for f in FAULTS if f["type"] == kind and f["t0"] <= t < f["t0"] + f["duration"]]

    def on_scan(self, m):
        if self.active("lidar_dropout"):
            self.log["dropped_scans"] += 1
            return
        if self.active("blind"):
            self.log["blind_scans"] += 1
            m.ranges = [math.inf] * len(m.ranges)
        self.pub_scan.publish(m)

    def on_odom(self, m):
        for f in self.active("odom_slip"):
            m.twist.twist.linear.x *= 1.0 + f["scale"]
            self.log["slipped_odom"] += 1
        self.pub_odom.publish(m)

    def on_imu(self, m):
        for f in self.active("imu_noise"):
            m.angular_velocity.z += f.get("bias", 0.0) + self.rng.gauss(0.0, f["sigma"])
            self.log["noisy_imu"] += 1
        self.pub_imu.publish(m)


def main():
    rclpy.init(args=sys.argv)
    n = Proxy()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        json.dump({"faults": FAULTS, **n.log}, open(args.faults + ".applied.json", "w"))


main()
