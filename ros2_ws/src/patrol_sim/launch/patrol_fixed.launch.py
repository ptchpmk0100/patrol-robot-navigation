"""Ticket 16: fixed world, bridge, ground-truth recorder, Nav2 baseline stack and the mission runner.

The launch shuts everything down when the mission runner exits (the recorder then writes its harness section).
"""
from launch import LaunchDescription
import json

from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackagePrefix, FindPackageShare


def _map_to_odom(context):
    """Localization stand-in for this ticket: the start pose is known, and Gazebo's odometry starts at zero there,
    so map -> odom is the start pose from the mission spec. AMCL replaces this in ticket 20."""
    x, y, yaw = json.load(open(LaunchConfiguration("mission").perform(context)))["start_pose"]
    return [Node(package="tf2_ros", executable="static_transform_publisher", name="map_to_odom", output="screen",
                 arguments=["--x", str(x), "--y", str(y), "--yaw", str(yaw), "--frame-id", "map", "--child-frame-id", "odom"],
                 parameters=[{"use_sim_time": True}])]


def generate_launch_description():
    share = FindPackageShare("patrol_sim")
    lib = PathJoinSubstitution([FindPackagePrefix("patrol_sim"), "lib", "patrol_sim"])
    run_dir = LaunchConfiguration("run_dir")
    seed = LaunchConfiguration("seed")
    mission = LaunchConfiguration("mission")
    params = PathJoinSubstitution([share, "config", "nav2_patrol.yaml"])
    sim = {"use_sim_time": True}

    def nav2(pkg, exe, name=None, remap=(), extra=()):
        return Node(package=pkg, executable=exe, name=name or exe, output="screen",
                    parameters=[params, sim, *extra], remappings=list(remap))

    mission_node = ExecuteProcess(
        cmd=["python3", PathJoinSubstitution([lib, "mission.py"]), "--mission", mission,
             "--out", PathJoinSubstitution([run_dir, "stack_log.json"]), "--hold-file", LaunchConfiguration("hold_file"), "--ros-args", "-p", "use_sim_time:=true"],
        output="screen")
    return LaunchDescription([
        DeclareLaunchArgument("run_dir", description="folder that receives run_record.jsonl and stack_log.json"),
        DeclareLaunchArgument("seed", default_value="42"),
        DeclareLaunchArgument("hold_file", default_value="", description="optional: mission waits for this file to exist"),
        DeclareLaunchArgument("mission", default_value=PathJoinSubstitution([share, "missions", "patrol_fixed.json"])),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", PathJoinSubstitution([share, "models"])),
        # simulator, bridge, recorder (the recorder listens to Gazebo only)
        ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "--headless-rendering", "-v", "1", "--seed", seed,
                            PathJoinSubstitution([share, "worlds", "patrol_fixed.sdf"])], output="screen"),
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             parameters=[{"config_file": PathJoinSubstitution([share, "config", "bridge.yaml"]), "use_sim_time": True}]),
        ExecuteProcess(cmd=["python3", PathJoinSubstitution([lib, "recorder.py"]), "--world", "patrol_fixed", "--seed", seed,
                            "--out", PathJoinSubstitution([run_dir, "run_record.jsonl"])], output="screen"),
        # transforms and the scan
        Node(package="patrol_sim", executable="odom_tf.py", name="odom_tf", output="screen"),
        OpaqueFunction(function=_map_to_odom),
        Node(package="tf2_ros", executable="static_transform_publisher", name="base_to_lidar", output="screen",
             arguments=["--z", "0.35", "--frame-id", "base_link", "--child-frame-id", "lidar_link"], parameters=[sim]),
        Node(package="pointcloud_to_laserscan", executable="pointcloud_to_laserscan_node", name="pointcloud_to_laserscan",
             output="screen", parameters=[params, sim], remappings=[("cloud_in", "/points"), ("scan", "/scan")]),
        # Nav2
        Node(package="nav2_map_server", executable="map_server", name="map_server", output="screen",
             parameters=[params, sim, {"yaml_filename": PathJoinSubstitution([share, "maps", "patrol_fixed.yaml"])}]),
        nav2("nav2_planner", "planner_server", "planner_server"),
        nav2("nav2_controller", "controller_server", "controller_server", remap=[("cmd_vel", "cmd_vel_nav")]),
        nav2("nav2_behaviors", "behavior_server", "behavior_server", remap=[("cmd_vel", "cmd_vel_nav")]),
        nav2("nav2_velocity_smoother", "velocity_smoother", "velocity_smoother",
             remap=[("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel_smoothed")]),
        nav2("nav2_collision_monitor", "collision_monitor", "collision_monitor"),
        nav2("nav2_waypoint_follower", "waypoint_follower", "waypoint_follower"),
        nav2("nav2_bt_navigator", "bt_navigator", "bt_navigator"),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             output="screen", parameters=[params, sim]),
        mission_node,
        RegisterEventHandler(OnProcessExit(target_action=mission_node, on_exit=[EmitEvent(event=Shutdown(reason="mission finished"))])),
    ])
