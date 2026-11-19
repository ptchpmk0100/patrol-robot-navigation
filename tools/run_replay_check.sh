#!/usr/bin/env bash
# check-replay: the ROS and Gazebo environment, then the replay check (ticket 27).
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
exec python3 tools/check_replay.py "$@"
