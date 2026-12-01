"""Campus-only GNSS bridge, dropout gate, and wheel/IMU/GNSS localization."""

import json
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from patrol_gnss.core import configured_localization


def _localization_nodes(context):
    layout = json.loads(Path(LaunchConfiguration("layout").perform(context)).read_text())
    configured = configured_localization(layout)
    share = FindPackageShare("patrol_sim")
    localization = PathJoinSubstitution([share, "config", "campus_localization.yaml"])
    sim = {"use_sim_time": True}
    return [
        Node(package="robot_localization", executable="ekf_node", name="ekf_odom", output="screen",
             parameters=[localization, sim, {"initial_state": configured["initial_state"]}],
             remappings=[("odometry/filtered", "/odometry/local")]),
        Node(package="robot_localization", executable="navsat_transform_node", name="navsat_transform", output="screen",
             parameters=[localization, sim, {"datum": configured["datum"]}],
             remappings=[("imu", "/imu/data"), ("gps/fix", "/gnss/fix"),
                         ("odometry/filtered", "/odometry/map"), ("odometry/gps", "/odometry/gps")]),
        Node(package="robot_localization", executable="ekf_node", name="ekf_map", output="screen",
             parameters=[localization, sim, {"initial_state": configured["initial_state"]}],
             remappings=[("odometry/filtered", "/odometry/map")]),
    ]


def generate_launch_description():
    share = FindPackageShare("patrol_sim")
    sim = {"use_sim_time": True}
    return LaunchDescription([
        DeclareLaunchArgument("world", description="generated campus SDF"),
        DeclareLaunchArgument("layout", description="campus layout JSON used by the dropout gate"),
        DeclareLaunchArgument("seed", default_value="42"),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", PathJoinSubstitution([share, "models"])),
        ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "--headless-rendering", "-v", "1", "--seed",
                            LaunchConfiguration("seed"), LaunchConfiguration("world")], output="screen"),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="campus_bridge", output="screen",
             parameters=[{"config_file": PathJoinSubstitution([share, "config", "campus_bridge.yaml"]), **sim}]),
        Node(package="patrol_sim", executable="gnss_dropout.py", name="gnss_dropout", output="screen",
             parameters=[sim, {"layout_path": LaunchConfiguration("layout")}]),
        OpaqueFunction(function=_localization_nodes),
    ])
