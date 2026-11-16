#!/usr/bin/env bash
# Run every built acceptance gate and the unit suite; print one row per gate.
# Exit nonzero if any gate fails. Gates for unbuilt tickets are not listed.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 \
       PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
PY=.venv/bin/python

UNIT=("pytest")
LEGACY=(check-feasibility check-sensor-world check-lidar-map check-scan-localization
        check-exploration check-delivery check-demo-preview check-real-scan-replay)
INDUSTRIAL=(check-industrial-feasibility check-industrial-layouts check-industrial-sensors
            check-industrial-pickup check-industrial-unload check-industrial-replay
            check-industrial-localization check-industrial-pickup-route
            check-industrial-order check-industrial-traffic check-industrial-blockage
            check-industrial-loop check-industrial-risk
            check-industrial-navigation-faults check-industrial-transfer-faults)
GENERATED=(check-industrial-generator-v2 check-industrial-global-planner-v2
           check-industrial-navigation-stack-v2 check-industrial-benchmark-smoke-v2)

failures=0
row() {  # name, seconds, verdict
    printf '%-42s %5ss  %s\n' "$1" "$2" "$3"
}
run() {  # name, command...
    local name=$1; shift
    local start=$SECONDS output status
    output=$("$@" 2>&1); status=$?
    if [ $status -eq 0 ]; then
        row "$name" $((SECONDS - start)) PASS
    else
        failures=$((failures + 1))
        row "$name" $((SECONDS - start)) "FAIL: $(printf '%s' "$output" | tail -1 | cut -c1-90)"
    fi
}

run pytest $PY -m pytest -p no:cacheprovider -q
for gate in "${LEGACY[@]}"; do run "$gate" $PY acceptance/check.py "$gate"; done
for gate in "${INDUSTRIAL[@]}"; do run "$gate" $PY acceptance/industrial_check.py "$gate"; done
for gate in "${GENERATED[@]}"; do run "$gate" $PY acceptance/generated_benchmark_check.py "$gate"; done

echo "failed gates: $failures"
[ $failures -eq 0 ]
