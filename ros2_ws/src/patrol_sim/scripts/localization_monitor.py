#!/usr/bin/env python3
"""Localization monitor and kidnap recovery (ticket 36; part of the stack under test, on simulated time).

Measures how well the scan fits the map at the pose AMCL reports: the share of scan endpoints that land on an occupied map cell (or next to one).
In a good localization this is high; after the robot is carried somewhere else it collapses. When it stays below `low_ratio` for `bad_s` seconds:
  1. /localization/ok goes false (latched; the patrol tree holds its goal and waits),
  2. AMCL is asked for global localization (/reinitialize_global_localization): particles spread over the free space of the map,
  3. if a wall prevents turning, the robot first drives a gentle arc away while keeping a stable forward/reverse choice; otherwise it turns in place
     (angular velocity on cmd_vel_nav, below the collision monitor and velocity smoother), then drives a short stretch forward when clear,
  4. when the share is back above `ok_ratio` for `ok_s` seconds, /localization/ok goes true again and the tree resumes.
If recovery has not succeeded after `max_recovery_s`, ok stays false, the robot stands still and the tree times out into a safe stop.
usage: localization_monitor.py --ros-args -p use_sim_time:=true
"""
import math, sys, time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))      # symlink install: this file lives in the repository
from patrol_safety.hit_ratio import hit_ratio, occupied_dilated  # noqa: E402
from patrol_safety.recovery_motion import recovery_velocity  # noqa: E402


class Monitor(Node):
    def __init__(self):
        super().__init__("localization_monitor")
        self.low_ratio = self.declare_parameter("low_ratio", 0.7).value
        self.ok_ratio = self.declare_parameter("ok_ratio", 0.9).value
        # a hit is an endpoint within this many map cells of a wall (0.05 m each). 1 cell was tighter than AMCL itself: on seeds 310 to 312 a pose off by
        # 0.07 m (median) put 37 % of scans under low_ratio; at 3 cells 0.4 % are, and no sampled wrong pose (over 1 m off) reached ok_ratio.
        self.tolerance_cells = self.declare_parameter("tolerance_cells", 3).value
        self.bad_s = self.declare_parameter("bad_s", 2.0).value
        self.ok_s = self.declare_parameter("ok_s", 2.0).value
        self.max_recovery_s = self.declare_parameter("max_recovery_s", 90.0).value
        self.spin_rate = self.declare_parameter("spin_rate", 0.6).value
        self.tf = Buffer()
        TransformListener(self.tf, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.map = None
        self.create_subscription(OccupancyGrid, "/map", self.on_map, latched)
        self.create_subscription(LaserScan, "/scan", self.on_scan, QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.ok_pub = self.create_publisher(Bool, "/localization/ok", latched)
        self.state_pub = self.create_publisher(String, "/localization/state", 10)
        self.cmd = self.create_publisher(Twist, "cmd_vel_nav", 10)
        self.reinit = self.create_client(Empty, "/reinitialize_global_localization")
        self.scan = None
        self.state = "ok"
        self.escape_direction = 0
        self.ratio = None
        self.bad_since = self.good_since = self.recovery_start = None
        self.events = []
        self.publish_ok(True)
        self.create_timer(0.5, self.step)
        self.create_timer(0.1, self.drive)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def publish_ok(self, ok):
        self.ok_pub.publish(Bool(data=ok))

    def on_map(self, m):
        grid = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        self.map = (occupied_dilated(grid, self.tolerance_cells), m.info.resolution, m.info.origin.position.x, m.info.origin.position.y)

    def on_scan(self, m):
        self.scan = m

    def current_ratio(self):
        if self.map is None or self.scan is None:
            return None
        try:
            t = self.tf.lookup_transform("map", self.scan.header.frame_id, rclpy.time.Time())
        except Exception:                                        # noqa: BLE001 - transform not there yet
            return None
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        s = self.scan
        ang = s.angle_min + np.arange(len(s.ranges)) * s.angle_increment
        r = np.asarray(s.ranges, dtype=float)
        ok = np.isfinite(r) & (r > 0.3) & (r < s.range_max - 0.1)
        x, y = r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok])
        mx = t.transform.translation.x + x * math.cos(yaw) - y * math.sin(yaw)
        my = t.transform.translation.y + x * math.sin(yaw) + y * math.cos(yaw)
        dilated, res, ox, oy = self.map
        return hit_ratio(dilated, res, ox, oy, np.stack([mx, my], axis=1))

    def set_state(self, new):
        if new != self.state:
            self.events.append({"t": round(self.now(), 2), "from": self.state, "to": new, "ratio": None if self.ratio is None else round(self.ratio, 3)})
            self.get_logger().info(f"localization {self.state} -> {new} (hit ratio {self.ratio})")
            self.state = new
            self.state_pub.publish(String(data=new))

    def step(self):
        r = self.current_ratio()
        if r is None:
            return
        self.ratio = r if self.ratio is None else 0.5 * self.ratio + 0.5 * r
        t = self.now()
        if self.state == "ok":
            if self.ratio < self.low_ratio:
                self.bad_since = self.bad_since or t
                if t - self.bad_since >= self.bad_s:
                    self.set_state("recovering")
                    self.recovery_start, self.good_since = t, None
                    self.escape_direction = 0
                    self.publish_ok(False)
                    if self.reinit.service_is_ready():
                        self.reinit.call_async(Empty.Request())
            else:
                self.bad_since = None
        elif self.state == "recovering":
            if self.ratio >= self.ok_ratio:
                self.good_since = self.good_since or t
                if t - self.good_since >= self.ok_s:
                    self.set_state("ok")
                    self.bad_since = None
                    self.publish_ok(True)
            else:
                self.good_since = None
            if t - self.recovery_start > self.max_recovery_s:
                self.set_state("failed")                       # stays false: the robot stands still, the patrol tree times out into a safe stop
        elif self.state == "failed" and self.ratio >= self.ok_ratio:
            self.good_since = self.good_since or t
            if t - self.good_since >= self.ok_s:               # it found itself after all
                self.set_state("ok")
                self.publish_ok(True)

    def drive(self):
        if self.state != "recovering":
            return
        phase = (self.now() - self.recovery_start) % 20.0         # 12 s of turning, then up to 4 s of forward motion when the way is free, then repeat
        if self.scan is None:
            ranges, angles = [], []
        else:
            ranges = self.scan.ranges
            angles = self.scan.angle_min + np.arange(len(ranges)) * self.scan.angle_increment
        linear, angular, self.escape_direction = recovery_velocity(
            phase, ranges, angles, spin_rate=self.spin_rate, direction=self.escape_direction
        )
        msg = Twist()
        msg.linear.x = linear
        msg.angular.z = angular
        self.cmd.publish(msg)


def main():
    rclpy.init()
    node = Monitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        import json
        print("localization_monitor events:", json.dumps(node.events), file=sys.stderr)


if __name__ == "__main__":
    main()
