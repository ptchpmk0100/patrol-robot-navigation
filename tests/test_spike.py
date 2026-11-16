"""The verifier must reject a rover that reports motion without moving."""

import json
import os
import subprocess
import sys


def _run(*args):
    return subprocess.run([sys.executable, "-m", "mobile_fusion.verify", "--case", "spike", *args],
                          capture_output=True, text=True,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=20)


def test_spike_reads_mujoco_pose_and_rejects_stationary_fault():
    good = _run()
    bad = _run("--fault", "stationary")
    assert good.returncode == 0
    assert json.loads(good.stdout)["distance_m"] > 0.15
    assert bad.returncode != 0
