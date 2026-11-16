#!/usr/bin/env bash
# Fetch the attributed Intel Research Lab log (see data/ATTRIBUTION.md), pinned by hash.
set -euo pipefail
cd "$(dirname "$0")/.."
target=data/intel_raw.carmen
expected=8db0ad6231b48bad4118e6a2dc78e83213b2c306be3b4ed80a90969891abfe7b
if [ ! -f "$target" ]; then
  mkdir -p data
  curl -fsS --max-time 300 \
    http://ais.informatik.uni-freiburg.de/slamevaluation/datasets/intel.clf -o "$target.part"
  mv "$target.part" "$target"
fi
echo "$expected  $target" | sha256sum --check --quiet
echo "ok $target"
