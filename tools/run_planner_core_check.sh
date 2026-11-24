#!/usr/bin/env bash
# check-planner-core (ticket 31): build the planner core and run its unit tests on the costmap library. No simulator, no ROS graph.
# Exit 0 only if every test passes: valid paths, no obstacle hit, clearance not below the baseline on the clearance cases, same input same path.
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
colcon --log-base ros2_ws/log build --symlink-install --base-paths ros2_ws/src --build-base ros2_ws/build --install-base ros2_ws/install \
  --packages-select patrol_risk_planner >/dev/null
exec ros2_ws/build/patrol_risk_planner/test_core "$@"
