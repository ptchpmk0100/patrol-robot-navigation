#!/usr/bin/env python3
"""Publish the transform odom -> base_link from the /odom message (the bridge does not carry Gazebo's TF).

Uses simulated time: the transform carries the stamp of the odometry message, which comes from /clock.
"""
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class OdomTf(Node):
    def __init__(self):
        super().__init__("odom_tf", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.br = TransformBroadcaster(self)
        self.create_subscription(Odometry, "/odom", self.on_odom, 50)

    def on_odom(self, m):
        t = TransformStamped()
        t.header = m.header
        t.child_frame_id = m.child_frame_id or "base_link"
        p = m.pose.pose
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p.position.x, p.position.y, p.position.z
        t.transform.rotation = p.orientation
        self.br.sendTransform(t)


def main():
    rclpy.init()
    rclpy.spin(OdomTf())


if __name__ == "__main__":
    main()
