"""Ticket 43: the campus GNSS localization plus Nav2 for GPS-waypoint routes."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EqualsSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare("patrol_sim")
    params = PathJoinSubstitution([share, "config", "campus_nav2.yaml"])
    sim = {"use_sim_time": True}

    def nav2(package, executable, name=None, remappings=(), extra=()):
        return Node(package=package, executable=executable, name=name or executable, output="screen",
                    parameters=[params, sim, *extra], remappings=list(remappings))

    return LaunchDescription([
        DeclareLaunchArgument("world", description="generated campus SDF"),
        DeclareLaunchArgument("layout", description="campus layout JSON of this route's start pose"),
        DeclareLaunchArgument("map", description="generated static map YAML"),
        DeclareLaunchArgument("mask", description="generated keep-out mask YAML"),
        DeclareLaunchArgument("projection", default_value="ramp_safe",
                              description="ramp_safe, or naive (height cut; the ramp check's negative control)"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([share, "launch", "campus_gnss.launch.py"])),
            launch_arguments={"world": LaunchConfiguration("world"), "layout": LaunchConfiguration("layout")}.items()),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="campus_lidar_bridge", output="screen",
             parameters=[{"config_file": PathJoinSubstitution([share, "config", "campus_lidar_bridge.yaml"]), **sim}]),
        Node(package="tf2_ros", executable="static_transform_publisher", name="base_to_lidar", output="screen",
             arguments=["--z", "0.35", "--frame-id", "base_link", "--child-frame-id", "lidar_link"], parameters=[sim]),
        Node(package="patrol_sim", executable="ramp_scan.py", name="ramp_scan", output="screen", parameters=[sim],
             condition=IfCondition(EqualsSubstitution(LaunchConfiguration("projection"), "ramp_safe"))),
        Node(package="pointcloud_to_laserscan", executable="pointcloud_to_laserscan_node", name="pointcloud_to_laserscan",
             output="screen", parameters=[params, sim], remappings=[("cloud_in", "/points"), ("scan", "/scan")],
             condition=UnlessCondition(EqualsSubstitution(LaunchConfiguration("projection"), "ramp_safe"))),
        nav2("nav2_map_server", "map_server", extra=[{"yaml_filename": LaunchConfiguration("map")}]),
        nav2("nav2_map_server", "map_server", "keepout_mask_server",
             extra=[{"yaml_filename": LaunchConfiguration("mask")}]),
        nav2("nav2_map_server", "costmap_filter_info_server"),
        nav2("nav2_planner", "planner_server"),
        nav2("nav2_controller", "controller_server", remappings=[("cmd_vel", "cmd_vel_nav")]),
        nav2("nav2_behaviors", "behavior_server", remappings=[("cmd_vel", "cmd_vel_nav")]),
        nav2("nav2_velocity_smoother", "velocity_smoother",
             remappings=[("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel_smoothed")]),
        nav2("nav2_collision_monitor", "collision_monitor"),
        nav2("nav2_waypoint_follower", "waypoint_follower"),
        nav2("nav2_bt_navigator", "bt_navigator"),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             output="screen", parameters=[params, sim]),
    ])
