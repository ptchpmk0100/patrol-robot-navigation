.PHONY: check-feasibility check-sensor-world check-lidar-map check-scan-localization check-exploration check-delivery check-demo-preview check-loop-closure check-risk-policy check-recovery check-disturbances check-heldout check-real-scan-replay check-final-demo check-release

check-feasibility check-sensor-world check-lidar-map check-scan-localization check-exploration check-delivery check-demo-preview check-loop-closure check-risk-policy check-recovery check-disturbances check-heldout check-real-scan-replay check-final-demo check-release: setup
	.venv/bin/python acceptance/check.py $@
