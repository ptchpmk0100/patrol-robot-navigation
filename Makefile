.PHONY: setup test demo verify-isolation benchmark courier-preview industrial-preview industrial-development-v2 industrial-heldout-v2 generated-preview fetch-real-scan real-scan-replay industrial-coexistence industrial-final-demo check-regressions

export UV_CACHE_DIR := $(CURDIR)/.uv-cache
export PYTHONDONTWRITEBYTECODE := 1
export PYTHONPATH := src
export CUDA_VISIBLE_DEVICES := -1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD := 1

setup:
	uv sync --frozen

test: setup
	.venv/bin/python -m pytest

demo: setup
	bash tools/run_isolated.sh .venv/bin/python -m mobile_fusion.demo --out outputs/demo.mp4

verify-isolation:
	bash tools/run_isolated.sh .venv/bin/python -m mobile_fusion.verify --case isolation

benchmark:
	bash tools/run_isolated.sh .venv/bin/python -m mobile_fusion.verify --case benchmark --seeds 50

courier-preview: setup
	.venv/bin/python -m mobile_fusion.courier_video

industrial-preview: setup
	.venv/bin/python -m mobile_fusion.industrial.video

industrial-development-v2: setup
	bash tools/run_isolated.sh .venv/bin/python -m mobile_fusion.industrial.development_v2 \
		--workers 4 --output outputs/generated_benchmark/development

# One generated-warehouse (v2) order as video (GPU/EGL render).
# Override: make generated-preview SEED=9011 FAMILY=cross ORDER=bay_a POLICY=risk
SEED ?= 9011
FAMILY ?= cross
ORDER ?= bay_a
POLICY ?= risk
generated-preview: setup
	.venv/bin/python -m mobile_fusion.industrial.video --generated-seed $(SEED) \
		--family $(FAMILY) --order $(ORDER) --policy $(POLICY)

# Public Intel Lab laser log (see data/ATTRIBUTION.md) -> qualitative maps.
fetch-real-scan:
	bash tools/fetch_real_scan.sh

real-scan-replay: setup fetch-real-scan
	.venv/bin/python -m mobile_fusion.radish --compare

# Optional: measure coexistence with a co-running project (see tools/coexistence.py --help);
# never writes to the other project.
industrial-coexistence: setup
	.venv/bin/python tools/coexistence.py

# Final demo video (GPU/EGL render): pickup, crossing traffic, delivery, return.
industrial-final-demo: setup
	.venv/bin/python -m mobile_fusion.industrial.video --final

# Sealed held-out benchmark. Runs ONCE; refuses a second attempt.
industrial-heldout-v2: setup
	bash tools/run_isolated.sh .venv/bin/python -m mobile_fusion.industrial.heldout_v2 --workers 4

# Every built gate plus unit tests; fails if any regressed.
check-regressions: setup
	bash tools/check_regressions.sh

include acceptance/targets.mk
include acceptance/industrial_targets.mk
include acceptance/generated_benchmark_targets.mk

.PHONY: check-skeleton
check-skeleton:
	bash tools/run_skeleton_check.sh

.PHONY: check-evaluator
check-evaluator: setup
	.venv/bin/python -m pytest tests/test_patrol_eval.py -q

.PHONY: check-patrol-fixed
check-patrol-fixed:
	bash tools/run_patrol_check.sh

.PHONY: check-campaign
check-campaign:
	bash tools/run_campaign_check.sh

.PHONY: check-worlds
check-worlds: setup
	.venv/bin/python tools/check_worlds.py

.PHONY: check-mapping
check-mapping:
	bash tools/run_mapping_check.sh

.PHONY: check-bakeoff
check-bakeoff:
	bash tools/run_bakeoff_check.sh

.PHONY: check-bakeoff-extra
check-bakeoff-extra:
	python3 tools/check_bakeoff_extra.py

.PHONY: check-planner-core
check-planner-core:
	bash tools/run_planner_core_check.sh

.PHONY: check-plugin-swap
check-plugin-swap:
	python3 tools/check_plugin_swap.py $(ARGS)

.PHONY: check-voronoi
check-voronoi: setup
	PYTHONPATH=src .venv/bin/python tools/check_voronoi.py

.PHONY: check-controllers
check-controllers:
	bash tools/run_ros_tool.sh tools/check_controllers.py $(ARGS)

.PHONY: check-kidnap
check-kidnap:
	bash tools/run_ros_tool.sh tools/check_kidnap.py $(ARGS)

.PHONY: check-safety
check-safety:
	bash tools/run_ros_tool.sh tools/check_safety.py $(ARGS)

.PHONY: check-benchmark-sealed
check-benchmark-sealed:
	python3 tools/sealed_benchmark.py check

.PHONY: check-bt
check-bt:
	bash tools/run_ros_tool.sh tools/check_bt.py $(ARGS)

.PHONY: check-localization
check-localization:
	bash tools/run_localization_check.sh

.PHONY: check-benchmark-dev
check-benchmark-dev:
	bash tools/run_benchmark_dev.sh

.PHONY: check-replay
check-replay:
	bash tools/run_replay_check.sh

.PHONY: check-faults check-dynamic check-estop
check-faults:
	bash tools/run_faults_check.sh

check-dynamic:
	bash tools/run_dynamic_check.sh

check-estop:
	bash tools/run_estop_check.sh

.PHONY: check-showcase demo-video
check-showcase:
	bash tools/run_demo_video.sh --no-video

demo-video:
	bash tools/run_demo_video.sh

.PHONY: check-voronoi-patrol
check-voronoi-patrol:
	python3 tools/check_voronoi_patrol.py $(ARGS)

.PHONY: check-campus
check-campus:
	bash tools/run_ros_tool.sh tools/check_campus.py $(ARGS)

.PHONY: check-gnss
check-gnss:
	bash tools/run_ros_tool.sh tools/check_gnss.py $(ARGS)

.PHONY: check-campus-route
check-campus-route:
	bash tools/run_ros_tool.sh tools/check_campus_route.py $(ARGS)

.PHONY: check-ramps
check-ramps:
	bash tools/run_ros_tool.sh tools/check_ramps.py $(ARGS)

.PHONY: check-campus-benchmark
check-campus-benchmark:
	bash tools/run_ros_tool.sh tools/check_campus_benchmark.py $(ARGS)
