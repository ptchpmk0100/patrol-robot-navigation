#!/usr/bin/env python3
"""Publish /scan from the ring-organised /points cloud, keeping ramps out of it (patrol_worlds.ground)."""

import sys
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from patrol_worlds import ground  # noqa: E402

SENSOR_HEIGHT_M = 0.51          # base_link 0.16 m above ground, lidar_link 0.35 m above base_link
ANGLE_LIMIT = 3.14159           # the model's horizontal field of view
MAX_RANGE_M = 25.0


class RampScan(Node):
    def __init__(self):
        super().__init__("ramp_scan")
        self.publisher = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/points", self.on_cloud, qos_profile_sensor_data)

    def on_cloud(self, message):
        if message.height < 2:
            self.get_logger().error("cloud is not ring-organised; no scan published", once=True)
            return
        offsets = {field.name: field.offset for field in message.fields}
        layout = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                           "offsets": [offsets[axis] for axis in "xyz"], "itemsize": message.point_step})
        points = np.frombuffer(bytes(message.data), dtype=layout).reshape(message.height, message.width)
        cloud = np.stack([points["x"], points["y"], points["z"]], axis=-1).astype(float)
        scan = LaserScan()
        scan.header = message.header
        scan.angle_min, scan.angle_max = -ANGLE_LIMIT, ANGLE_LIMIT
        scan.angle_increment = 2 * ANGLE_LIMIT / (message.width - 1)
        scan.range_min, scan.range_max = ground.MIN_RANGE_M, MAX_RANGE_M
        scan.scan_time = 0.1
        scan.ranges = [float(r) for r in ground.obstacle_ranges(cloud, SENSOR_HEIGHT_M)]
        self.publisher.publish(scan)


def main():
    rclpy.init(args=sys.argv)
    node = RampScan()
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
