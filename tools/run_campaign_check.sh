#!/usr/bin/env bash
# check-campaign: build the ROS 2 workspace, then run the campaign check (ticket 17).
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
colcon --log-base ros2_ws/log build --symlink-install --base-paths ros2_ws/src \
  --build-base ros2_ws/build --install-base ros2_ws/install >/dev/null
source ros2_ws/install/setup.bash 2>/dev/null || true
exec python3 tools/check_campaign.py "$@"
