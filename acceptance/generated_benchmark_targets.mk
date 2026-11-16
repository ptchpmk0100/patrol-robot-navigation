GENERATED_BENCHMARK_CHECKS := \
  check-industrial-generator-v2 \
  check-industrial-global-planner-v2 \
  check-industrial-navigation-stack-v2 \
  check-industrial-benchmark-smoke-v2 \
  check-industrial-development-v2 \
  check-industrial-heldout-v2

.PHONY: $(GENERATED_BENCHMARK_CHECKS)

$(GENERATED_BENCHMARK_CHECKS): setup
	.venv/bin/python acceptance/generated_benchmark_check.py $@
