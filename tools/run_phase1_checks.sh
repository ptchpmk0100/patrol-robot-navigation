#!/usr/bin/env bash
# Re-run every phase 1 verifier one after the other and keep every exit status.
# Nothing else may use the simulator meanwhile (parallel simulators raise the start-up failure rate), and nothing the runs read (launch file,
# models, config, generator, evaluator, scripts) may be edited while it runs. A failing check does not stop the sequence; the summary lists all.
# About 5.5 hours on a 12-core laptop. Output: outputs/phase1-checks/<time>/{status.txt,<check>.log}
set -uo pipefail
cd "$(dirname "$0")/.."
out="outputs/phase1-checks/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
run() {
  name="$1"; shift
  echo "== $name: $*  ($(date +%H:%M:%S))" | tee -a "$out/status.txt"
  "$@" > "$out/$name.log" 2>&1
  rc=$?
  echo "$name exit=$rc  ($(date +%H:%M:%S))" | tee -a "$out/status.txt"
}
run check-skeleton       bash tools/run_skeleton_check.sh
run check-worlds         make check-worlds
run check-showcase       bash tools/run_demo_video.sh --no-video
run check-patrol-fixed   bash tools/run_patrol_check.sh
run check-campaign       bash tools/run_campaign_check.sh
run check-faults         bash tools/run_faults_check.sh
run check-estop          bash tools/run_estop_check.sh --store-baseline
run check-mapping        bash tools/run_mapping_check.sh
run check-localization   bash tools/run_localization_check.sh
run check-dynamic        bash tools/run_dynamic_check.sh --parallel 2 --store-baseline
run check-benchmark-dev  bash tools/run_benchmark_dev.sh --parallel 2 --store-baseline
echo "--- summary ($out)" | tee -a "$out/status.txt"
grep " exit=" "$out/status.txt" | tee -a "$out/summary.txt"
