"""Walking skeleton: headless Gazebo world, ROS bridge, and the ground-truth recorder (outside ROS)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackagePrefix, FindPackageShare


def generate_launch_description():
    share = FindPackageShare("patrol_sim")
    run_dir = LaunchConfiguration("run_dir")
    seed = LaunchConfiguration("seed")
    world = PathJoinSubstitution([share, "worlds", "skeleton.sdf"])
    recorder = PathJoinSubstitution([FindPackagePrefix("patrol_sim"), "lib", "patrol_sim", "recorder.py"])
    return LaunchDescription([
        DeclareLaunchArgument("run_dir", description="folder that receives run_record.jsonl"),
        DeclareLaunchArgument("seed", default_value="42"),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", PathJoinSubstitution([share, "models"])),
        ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "--headless-rendering", "-v", "1", "--seed", seed, world], output="screen"),
        Node(package="ros_gz_bridge", executable="parameter_bridge",
             parameters=[{"config_file": PathJoinSubstitution([share, "config", "bridge.yaml"]), "use_sim_time": True}],
             output="screen"),
        ExecuteProcess(cmd=["python3", recorder, "--world", "skeleton", "--seed", seed,
                            "--out", PathJoinSubstitution([run_dir, "run_record.jsonl"])], output="screen"),
    ])
