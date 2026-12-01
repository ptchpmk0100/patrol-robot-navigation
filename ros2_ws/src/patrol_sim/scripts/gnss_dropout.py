#!/usr/bin/env python3
"""Campus simulator-side GNSS gate.

The gate observes the robot pose through Gazebo transport and forwards
``/gnss/raw`` to ``/gnss/fix`` only while the true robot position is outside
every dropout polygon in the campus layout. Simulator truth is used only for
this fault decision and is never published to or consumed by the estimator.
"""

import json
import sys
import threading
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node as RosNode
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from patrol_gnss.core import DropoutGate, configured_fix_covariance  # noqa: E402

from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GzNode


class GnssDropout(RosNode):
    def __init__(self):
        super().__init__("gnss_dropout")
        layout_path = self.declare_parameter("layout_path", "").value
        if not layout_path:
            raise RuntimeError("layout_path is required")
        layout = json.loads(Path(layout_path).read_text())
        self.gate = DropoutGate(layout["gnss_dropout_zones"])
        self.lock = threading.Lock()
        self.counts = {"raw": 0, "passed": 0, "withheld": 0, "startup": 0}
        self.last_zone = None
        self.fix_pub = self.create_publisher(NavSatFix, "/gnss/fix", qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, "/gnss/dropout_status", 10)
        self.create_subscription(NavSatFix, "/gnss/raw", self.on_fix, qos_profile_sensor_data)
        self.gz = GzNode()
        self.gz.subscribe(Pose_V, f'/world/{layout["name"]}/dynamic_pose/info', self.on_pose)

    def on_pose(self, message):
        for pose in message.pose:
            if pose.name != "patrol_bot":
                continue
            stamp = pose.header.stamp if pose.HasField("header") else message.header.stamp
            with self.lock:
                for fix, zone in self.gate.add_pose(stamp.sec + stamp.nsec * 1e-9,
                                                    pose.position.x, pose.position.y):
                    self._apply(fix, zone)
            return

    def on_fix(self, message):
        stamp = message.header.stamp
        with self.lock:
            self.counts["raw"] += 1
            for fix, zone in self.gate.add_fix(stamp.sec + stamp.nanosec * 1e-9, message):
                self._apply(fix, zone)

    def _apply(self, message, zone):
        """Forward or withhold one decided fix; the caller holds the lock."""
        if zone is None:
            message.position_covariance, message.position_covariance_type = configured_fix_covariance(
                message.position_covariance
            )
            self.fix_pub.publish(message)
            self.counts["passed"] += 1
        else:
            self.counts["withheld"] += 1
            if zone in DropoutGate.STARTUP:
                self.counts["startup"] += 1
        if zone != self.last_zone:
            self.get_logger().info(f"GNSS dropout zone: {zone or 'outside'}")
            self.last_zone = zone
        self.status_pub.publish(String(data=json.dumps({**self.counts, "zone": zone}, sort_keys=True)))


def main():
    rclpy.init(args=sys.argv)
    node = GnssDropout()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

