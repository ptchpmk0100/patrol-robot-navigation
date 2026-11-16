INDUSTRIAL_CHECKS := \
  check-industrial-feasibility \
  check-industrial-layouts \
  check-industrial-sensors \
  check-industrial-pickup \
  check-industrial-unload \
  check-industrial-replay \
  check-industrial-localization \
  check-industrial-pickup-route \
  check-industrial-order \
  check-industrial-traffic \
  check-industrial-blockage \
  check-industrial-preview \
  check-industrial-loop \
  check-industrial-risk \
  check-industrial-navigation-faults \
  check-industrial-transfer-faults \
  check-industrial-heldout \
  check-industrial-coexistence \
  check-industrial-final-demo \
  check-industrial-release

.PHONY: $(INDUSTRIAL_CHECKS)

$(INDUSTRIAL_CHECKS): setup
	.venv/bin/python acceptance/industrial_check.py $@
