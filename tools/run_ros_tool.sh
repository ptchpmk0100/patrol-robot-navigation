#!/usr/bin/env bash
# Build the ROS 2 workspace and run one of the check tools under the project's python path (tickets 36 onwards).
# usage: tools/run_ros_tool.sh tools/check_kidnap.py [args]
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
colcon --log-base ros2_ws/log build --symlink-install --base-paths ros2_ws/src \
  --build-base ros2_ws/build --install-base ros2_ws/install >/dev/null
source ros2_ws/install/setup.bash 2>/dev/null || true
export PYTHONPATH="$PWD/src:$PYTHONPATH"
tool="$1"; shift
exec python3 "$tool" "$@"
