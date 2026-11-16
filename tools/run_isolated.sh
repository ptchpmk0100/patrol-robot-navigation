#!/usr/bin/env bash
set -euo pipefail

if (( $# == 0 )); then
  echo 'usage: tools/run_isolated.sh COMMAND [ARG ...]' >&2
  exit 2
fi

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_dir"
export PYTHONPATH="$project_dir/src"
export PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export UV_CACHE_DIR="$project_dir/.uv-cache"
export CUDA_VISIBLE_DEVICES=-1
export ROS_DOMAIN_ID=42
export ROS_LOCALHOST_ONLY=1

exec systemd-run --user --scope -p MemoryMax=4G -p CPUQuota=400% \
  taskset -c 8-11 nice -n 10 "$@"
