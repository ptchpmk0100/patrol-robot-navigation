#!/usr/bin/env bash
# check-planner-offline (ticket 47): the planner alone on a generated world's true map, no simulator.
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
exec python3 tools/check_planner_offline.py "$@"
