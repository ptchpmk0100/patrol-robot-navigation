#!/usr/bin/env python3
"""Safety watchdog (ticket 37; part of the stack under test, on simulated time). Sits last in the velocity chain:
collision_monitor (cmd_vel_out_topic cmd_vel_checked) -> this node -> /cmd_vel -> the simulator. It passes the commands through while everything is
fine and publishes zero velocity while it is not:
  * a critical process is gone (a node died): hard stop, never released;
  * the LiDAR stream is older than scan_max_age_s: soft stop, released resume_after_s after the data is back (a gap pauses the mission, it does not end it).
/safety/ok (latched Bool) tells the patrol tree to hold its goal; every change is written to log_path (JSON). The decision logic is
patrol_safety.watchdog_core (unit tested without ROS). Processes are found by their name in /proc, so a SIGKILL is seen at once.
usage: safety_watchdog.py --ros-args -p use_sim_time:=true -p processes:="['controller_serv']" -p log_path:=safety_events.json
"""
import json, os, sys
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))      # symlink install: this file lives in the repository
from patrol_safety.watchdog_core import Watchdog  # noqa: E402


def running_names():
    names = set()
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                names.add(Path(f"/proc/{pid}/comm").read_text().strip())
            except OSError:
                continue
    return names


class Node_(Node):
    def __init__(self):
        super().__init__("safety_watchdog")
        procs = list(self.declare_parameter("processes", ["controller_serv", "planner_server", "bt_navigator", "collision_monit", "velocity_smoot"]).value)
        self.wd = Watchdog(procs, {"scan": self.declare_parameter("scan_max_age_s", 1.0).value},
                           resume_after_s=self.declare_parameter("resume_after_s", 1.0).value)
        self.log_path = self.declare_parameter("log_path", "safety_events.json").value
        self.last = {"scan": None}
        self.speed = 0.0
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.ok_pub = self.create_publisher(Bool, "/safety/ok", latched)
        self.state_pub = self.create_publisher(String, "/safety/state", latched)
        self.out = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Twist, "cmd_vel_checked", self.on_cmd, 10)
        self.create_subscription(LaserScan, "/scan", lambda m: self.last.__setitem__("scan", self.now()), QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(Odometry, "/odom", lambda m: setattr(self, "speed", m.twist.twist.linear.x), QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.state = "ok"
        self.t_first = None
        self.ok_pub.publish(Bool(data=True))
        self.create_timer(0.05, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, m):
        if self.state == "ok":
            self.out.publish(m)

    def tick(self):
        t = self.now()
        if t <= 0:
            return
        if self.t_first is None:
            self.t_first = t
            self.last["scan"] = t                       # the stream gets its first second of grace
        before = self.state
        names = running_names()
        present = {p for p in self.wd.processes if any(n.startswith(p) or p.startswith(n) for n in names)}
        self.state = self.wd.update(t, present, self.last)
        if self.state != "ok":
            self.out.publish(Twist())                   # zero velocity at 20 Hz for as long as the hold lasts
        if self.state != before:
            self.ok_pub.publish(Bool(data=self.state == "ok"))
            self.state_pub.publish(String(data=self.state))
            self.wd.events[-1]["speed_at_change"] = round(self.speed, 3)
            self.get_logger().warn(f"safety: {before} -> {self.state}: {self.wd.events[-1]}")
            self.flush()

    def flush(self):
        tmp = self.log_path + ".tmp"
        Path(tmp).write_text(json.dumps({"events": self.wd.events, "state": self.state}, indent=1))
        os.replace(tmp, self.log_path)


def main():
    rclpy.init()
    node = Node_()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.flush()


if __name__ == "__main__":
    main()
