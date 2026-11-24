"""Tickets 19 onwards: one launch for any generated world folder (world.sdf, map.yaml, mission.json).

mode:=slam   mapping run: slam_toolbox builds a map (and provides map -> odom) while the Nav2 baseline drives a waypoint mission over the
             true map given in the robot's start frame (map_yaml:=, mission:=); the mission runner saves the SLAM map to run_dir/slam_map.{pgm,yaml}.
mode:=amcl   the Nav2 baseline patrol with AMCL on a saved map and the wheel-IMU EKF; the estimate goes to run_dir/estimate.jsonl.
mode:=nav2   the Nav2 baseline patrol of ticket 16 on the world's own saved map (localization: fixed map -> odom from the start pose).
The ground-truth recorder listens to Gazebo only. The launch shuts everything down when the mission or route node exits.
"""
import json
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.events import matches_action
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition
from launch_ros.substitutions import FindPackagePrefix, FindPackageShare


def _build(context):
    world_dir = LaunchConfiguration("world_dir").perform(context)
    mode = LaunchConfiguration("mode").perform(context)
    run_dir = LaunchConfiguration("run_dir").perform(context)
    seed = LaunchConfiguration("seed").perform(context)
    mission_path = LaunchConfiguration("mission").perform(context) or f"{world_dir}/mission.json"
    mission = json.load(open(mission_path))
    share = FindPackageShare("patrol_sim").perform(context)
    lib = PathJoinSubstitution([FindPackagePrefix("patrol_sim"), "lib", "patrol_sim"]).perform(context)
    params = f"{share}/config/nav2_patrol.yaml"
    sim = {"use_sim_time": True}
    x, y, yaw = mission["start_pose"]

    nav_override = LaunchConfiguration("nav_params").perform(context)     # keys in these files (comma separated, later wins) win over nav2_patrol.yaml
    nav_files = [f for f in nav_override.split(",") if f]
    watchdog_on = LaunchConfiguration("watchdog").perform(context) == "true"

    def nav2(pkg, exe, name, remap=()):
        return Node(package=pkg, executable=exe, name=name, output="screen", parameters=[params] + nav_files + [sim] + ([{"cmd_vel_out_topic": "cmd_vel_checked"}] if (watchdog_on and name == "collision_monitor") else []),
                    remappings=list(remap))

    faults = LaunchConfiguration("fault_script").perform(context)
    bridge_cfg = f"{share}/config/{'bridge_fault.yaml' if faults else 'bridge.yaml'}"
    scan_out = "/scan_raw" if faults else "/scan"       # in fault runs the proxy sits between the sensors and the stack
    actions = [
        ExecuteProcess(cmd=["gz", "sim", "-s", "-r", "--headless-rendering", "-v", "1", "--seed", seed, f"{world_dir}/{LaunchConfiguration('world_file').perform(context)}"], output="screen"),
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             parameters=[{"config_file": bridge_cfg, "use_sim_time": True}]),
        ExecuteProcess(cmd=["python3", f"{lib}/recorder.py", "--world", mission["world"], "--seed", seed, "--out", f"{run_dir}/run_record.jsonl"],
                       output="screen"),
        Node(package="tf2_ros", executable="static_transform_publisher", name="base_to_lidar", output="screen",
             arguments=["--z", "0.35", "--frame-id", "base_link", "--child-frame-id", "lidar_link"], parameters=[sim]),
        Node(package="pointcloud_to_laserscan", executable="pointcloud_to_laserscan_node", name="pointcloud_to_laserscan", output="screen",
             parameters=[params, sim], remappings=[("cloud_in", "/points"), ("scan", scan_out)]),
    ]
    if Path(f"{world_dir}/scenario.json").exists():       # dynamic scenario: harness-side driver moves the obstacles (Gazebo transport only)
        actions.append(ExecuteProcess(cmd=["python3", f"{lib}/scenario_driver.py", "--scenario", f"{world_dir}/scenario.json",
                                           "--out", f"{run_dir}/scenario_applied.json"], output="screen"))
    video_dir = LaunchConfiguration("video_dir").perform(context)
    if video_dir:                                           # demo video: a spectator camera in the world, frames saved as PNG (ticket 25)
        actions.append(ExecuteProcess(cmd=["python3", f"{lib}/video_recorder.py", "--topic", "/spectator/image", "--out", video_dir], output="screen"))
    chase_dir = LaunchConfiguration("chase_dir").perform(context)
    if chase_dir:                                           # the chase camera on the showcase robot
        actions.append(ExecuteProcess(cmd=["python3", f"{lib}/video_recorder.py", "--topic", "/chase/image", "--out", chase_dir], output="screen"))
    overlay_log = LaunchConfiguration("overlay_log").perform(context)
    if overlay_log:                                         # scan and planned path for the video overlay (listens only)
        actions.append(ExecuteProcess(cmd=["python3", f"{lib}/overlay_logger.py", "--out", overlay_log, "--ros-args", "-p", "use_sim_time:=true"], output="screen"))
    scripts = Path(__file__).resolve().parent.parent / "scripts"           # symlink install: the repository's scripts folder
    if watchdog_on:                                         # ticket 37: last element of the velocity chain, holds the robot on a dead node or a LiDAR gap
        procs = LaunchConfiguration("watchdog_processes").perform(context)
        actions.append(ExecuteProcess(cmd=["python3", str(scripts / "safety_watchdog.py"), "--ros-args", "-p", "use_sim_time:=true",
                                           "-p", f"log_path:={run_dir}/safety_events.json"] + (["-p", f"processes:={procs}"] if procs else []), output="screen"))
    if LaunchConfiguration("localization_monitor").perform(context) == "true":     # ticket 36: kidnap detection and recovery (amcl mode)
        actions.append(ExecuteProcess(cmd=["python3", str(scripts / "localization_monitor.py"), "--ros-args", "-p", "use_sim_time:=true"], output="screen"))
    kill = LaunchConfiguration("kill_node").perform(context)               # ticket 37 (harness side): "NAME@T" kills a process at simulated second T
    if kill:
        kname, kat = kill.split("@")
        actions.append(ExecuteProcess(cmd=["python3", str(scripts / "fault_kill.py"), "--name", kname, "--at", kat, "--out", f"{run_dir}/kill.json",
                                          "--ros-args", "-p", "use_sim_time:=true"], output="screen"))
    sensor_log = LaunchConfiguration("sensor_log").perform(context)
    if sensor_log:                                          # bake-off: the cloud and the IMU for offline replay (listens only)
        actions.append(ExecuteProcess(cmd=["python3", f"{lib}/sensor_logger.py", "--out", sensor_log, "--ros-args", "-p", "use_sim_time:=true"], output="screen"))
    if faults:
        actions.append(ExecuteProcess(cmd=["python3", f"{lib}/fault_proxy.py", "--faults", faults, "--ros-args", "-p", "use_sim_time:=true"], output="screen"))
    if mode in ("nav2",):
        actions.append(Node(package="patrol_sim", executable="odom_tf.py", name="odom_tf", output="screen"))
    else:                    # slam and amcl: the wheel-IMU EKF publishes odom -> base_link
        actions.append(Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node", output="screen",
                            parameters=[f"{share}/config/amcl_ekf.yaml", sim]))
    if mode not in ("slam", "nav2", "amcl"):
        raise RuntimeError(f"unknown mode {mode!r}")
    mission_cmd = ["python3", f"{lib}/mission.py", "--mission", mission_path, "--out", f"{run_dir}/stack_log.json",
                   "--hold-file", LaunchConfiguration("hold_file").perform(context)]
    legs = LaunchConfiguration("legs").perform(context)
    if legs:
        mission_cmd += ["--legs", legs]
    if LaunchConfiguration("bt").perform(context) == "true":
        gates = [g for g, on in (("/safety/ok", watchdog_on), ("/localization/ok", LaunchConfiguration("localization_monitor").perform(context) == "true")) if on]
        mission_cmd += ["--bt", "--bt-log", f"{run_dir}/bt_log.json"] + (["--bt-gates", ",".join(gates)] if gates else [])
    if mode == "slam":
        mission_cmd += ["--save-map", f"{run_dir}/slam_map"]
        # ticket 47: the transform chain the stack believes (map to odom = SLAM correction, odom to base_link = odometry), for run_dir/pose_log.jsonl
        actions.append(ExecuteProcess(cmd=["python3", f"{lib}/pose_logger.py", "--out", f"{run_dir}/pose_log.jsonl", "--ros-args", "-p", "use_sim_time:=true"], output="screen"))
    lm_extra = []
    if mode == "amcl":       # AMCL joins the lifecycle set, started right after the map server
        names = ["map_server", "amcl", "planner_server", "controller_server", "behavior_server", "velocity_smoother",
                 "collision_monitor", "waypoint_follower", "bt_navigator"]
        mission_cmd += ["--managed", ",".join(names)]
        lm = f"{run_dir}/lifecycle_override.yaml"
        open(lm, "w").write("/lifecycle_manager_navigation:\n  ros__parameters:\n    node_names: [" + ", ".join(f'"{n}"' for n in names) + "]\n")
        lm_extra = [lm]
    mission_node = ExecuteProcess(cmd=mission_cmd + ["--ros-args", "-p", "use_sim_time:=true"], output="screen")
    nav_map = "/nav_map" if mode == "slam" else "/map"      # while mapping, /map is slam_toolbox's; Nav2 drives on the true map
    override = []
    if mode == "slam":       # the global costmap's static layer must read the true map, not slam_toolbox's growing /map
        ov = f"{run_dir}/nav_map_override.yaml"
        open(ov, "w").write(
            "/global_costmap/global_costmap:\n  ros__parameters:\n    static_layer:\n      map_topic: /nav_map\n"
            # slower turns and a lower top speed while mapping: less wheel slip, so less odometry drift in the map
            "/controller_server:\n  ros__parameters:\n    FollowPath:\n      rotate_to_heading_angular_vel: 0.5\n      desired_linear_vel: 0.4\n"
            "/velocity_smoother:\n  ros__parameters:\n    max_velocity: [0.45, 0.0, 0.6]\n    min_velocity: [-0.3, 0.0, -0.6]\n")
        override = [ov]
    experiment = list(nav_files)                   # last, so an experiment file also beats the mapping override above
    map_yaml = LaunchConfiguration("map_yaml").perform(context) or f"{world_dir}/map.yaml"
    actions += [
        Node(package="nav2_map_server", executable="map_server", name="map_server", output="screen",
             parameters=[params, sim, {"yaml_filename": map_yaml}], remappings=[("map", nav_map)]),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", output="screen",
             parameters=[params, sim, *override, *experiment], remappings=[("map", nav_map)]),
        Node(package="nav2_controller", executable="controller_server", name="controller_server", output="screen",
             parameters=[params, sim, *override, *experiment], remappings=[("cmd_vel", "cmd_vel_nav")]),
        nav2("nav2_behaviors", "behavior_server", "behavior_server", remap=[("cmd_vel", "cmd_vel_nav")]),
        Node(package="nav2_velocity_smoother", executable="velocity_smoother", name="velocity_smoother", output="screen",
             parameters=[params, sim, *override, *experiment], remappings=[("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel_smoothed")]),
        nav2("nav2_collision_monitor", "collision_monitor", "collision_monitor"),
        nav2("nav2_waypoint_follower", "waypoint_follower", "waypoint_follower"),
        nav2("nav2_bt_navigator", "bt_navigator", "bt_navigator"),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation", output="screen",
             parameters=[params, sim, *lm_extra]),
        mission_node]
    if mode == "amcl":       # AMCL on the saved map (in the robot's start frame) publishes map -> odom; the estimate is logged for the evaluator
        actions += [Node(package="nav2_amcl", executable="amcl", name="amcl", output="screen", parameters=[f"{share}/config/amcl_ekf.yaml", sim] + ([LaunchConfiguration("amcl_params").perform(context)] if LaunchConfiguration("amcl_params").perform(context) else [])),
                    ExecuteProcess(cmd=["python3", f"{lib}/estimate_logger.py", "--out", f"{run_dir}/estimate.jsonl", "--ros-args", "-p",
                                        "use_sim_time:=true"], output="screen")]
    elif mode == "nav2":       # localization stand-in: map -> odom is the known start pose
        actions.append(Node(package="tf2_ros", executable="static_transform_publisher", name="map_to_odom", output="screen",
                            arguments=["--x", str(x), "--y", str(y), "--yaw", str(yaw), "--frame-id", "map", "--child-frame-id", "odom"],
                            parameters=[sim]))
    else:                    # mapping: slam_toolbox publishes map -> odom; the map and the mission are in the robot's start frame
        slam = LifecycleNode(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox", namespace="",
                             output="screen", parameters=[LaunchConfiguration("slam_params").perform(context) or f"{share}/config/slam_patrol.yaml", sim, {"use_lifecycle_manager": False}])
        configure = EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(slam), transition_id=Transition.TRANSITION_CONFIGURE))
        activate = RegisterEventHandler(OnStateTransition(
            target_lifecycle_node=slam, start_state="configuring", goal_state="inactive",
            entities=[EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(slam), transition_id=Transition.TRANSITION_ACTIVATE))]))
        actions += [slam, activate, configure]
    done = mission_node
    actions.append(RegisterEventHandler(OnProcessExit(target_action=done, on_exit=[EmitEvent(event=Shutdown(reason=f"{mode} finished"))])))
    return actions


def generate_launch_description():
    share = FindPackageShare("patrol_sim")
    return LaunchDescription([
        DeclareLaunchArgument("world_dir", description="folder with world.sdf, map.yaml, mission.json"),
        DeclareLaunchArgument("run_dir", description="folder that receives run_record.jsonl and the stack's own logs"),
        DeclareLaunchArgument("mode", default_value="nav2"),
        DeclareLaunchArgument("seed", default_value="42"),
        DeclareLaunchArgument("mission", default_value="", description="override of world_dir/mission.json"),
        DeclareLaunchArgument("slam_params", default_value="", description="slam mode: slam_toolbox parameter file (default config/slam_patrol.yaml); used by experiments"),
        DeclareLaunchArgument("nav_params", default_value="", description="experiments only: a Nav2 parameter file whose keys override config/nav2_patrol.yaml"),
        DeclareLaunchArgument("map_yaml", default_value="", description="override of world_dir/map.yaml (mapping runs: map in the start frame)"),
        DeclareLaunchArgument("world_file", default_value="world.sdf", description="SDF file inside world_dir (world_video.sdf adds a camera)"),
        DeclareLaunchArgument("video_dir", default_value="", description="if set, record the spectator camera into this new folder"),
        DeclareLaunchArgument("chase_dir", default_value="", description="if set, record the robot's chase camera into this new folder"),
        DeclareLaunchArgument("overlay_log", default_value="", description="if set, log the LiDAR scan and the planned path to this JSONL file"),
        DeclareLaunchArgument("fault_script", default_value="", description="fault runs: JSON fault script for the fault proxy (ticket 22)"),
        DeclareLaunchArgument("sensor_log", default_value="", description="if set, record the 3D point cloud and the IMU into this new folder (ticket 28, bake-off)"),
        DeclareLaunchArgument("watchdog", default_value="false", description="ticket 37: safety watchdog as the last element of the velocity chain"),
        DeclareLaunchArgument("watchdog_processes", default_value="", description="ticket 37: YAML list of the process names the watchdog supervises (default in the node)"),
        DeclareLaunchArgument("localization_monitor", default_value="false", description="ticket 36: scan-to-map monitor with kidnap recovery (amcl mode)"),
        DeclareLaunchArgument("amcl_params", default_value="", description="ticket 36: extra AMCL parameter file (for example augmented recovery)"),
        DeclareLaunchArgument("kill_node", default_value="", description="ticket 37, harness side: NAME@T kills the process NAME at simulated second T"),
        DeclareLaunchArgument("legs", default_value="", description="Voronoi patrol (ticket 34): route_legs.json for the mission runner"),
        DeclareLaunchArgument("bt", default_value="false", description="patrol behaviour tree (ticket 35) instead of the waypoint follower"),
        DeclareLaunchArgument("hold_file", default_value="", description="nav2 mode: mission waits for this file to exist"),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", [PathJoinSubstitution([share, "models"]), ":", PathJoinSubstitution([share, "models_fuel"])]),
        OpaqueFunction(function=_build),
    ])
