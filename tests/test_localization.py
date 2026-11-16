"""Public rollout seam: estimator output compared with independent MuJoCo truth."""

import numpy as np

from mobile_fusion.experiment import run_trial


def test_odometry_rollout_has_independent_truth_and_moves():
    result = run_trial(seed=4, duration=60.0, mode="odometry")
    assert result.truth.shape == result.estimate.shape == (1201, 3)
    assert np.isfinite(result.estimate).all()
    assert np.linalg.norm(result.truth[-1, :2] - result.truth[0, :2]) > 0.2


def test_imu_heading_fusion_beats_wheel_only_heading():
    odometry = run_trial(seed=4, duration=60.0, mode="odometry")
    fused = run_trial(seed=4, duration=60.0, mode="imu")
    angle_error = lambda path: np.angle(np.exp(1j * (path[:, 2] - odometry.truth[:, 2])))
    wheel_error = np.sqrt(np.mean(angle_error(odometry.estimate) ** 2))
    imu_error = np.sqrt(np.mean(angle_error(fused.estimate) ** 2))
    assert imu_error < 0.5 * wheel_error


def test_markers_reduce_position_error_and_dropout_removes_updates():
    odometry = run_trial(seed=4, duration=60.0, mode="odometry")
    fused = run_trial(seed=4, duration=60.0, mode="markers")
    rmse = lambda path: np.sqrt(np.mean(np.sum((path[:, :2] - odometry.truth[:, :2]) ** 2, axis=1)))
    assert rmse(fused.estimate) < 0.8 * rmse(odometry.estimate)
    assert fused.marker_updates[440:640].sum() == 0
    assert fused.marker_updates[:440].sum() > 0
