"""Independent scoring of localization against MuJoCo reference paths."""

import math
from statistics import NormalDist

import numpy as np

from mobile_fusion.experiment import run_trial


def position_rmse(truth: np.ndarray, estimate: np.ndarray) -> float:
    if truth.shape != estimate.shape or truth.ndim != 2 or truth.shape[1] != 3:
        raise ValueError("truth and estimate must be matching N-by-3 paths")
    return float(np.sqrt(np.mean(np.sum((truth[:, :2] - estimate[:, :2]) ** 2, axis=1))))


def final_nees(truth: np.ndarray, estimate: np.ndarray, covariance: np.ndarray) -> float:
    error = truth[-1] - estimate[-1]
    error[2] = (error[2] + math.pi) % (2 * math.pi) - math.pi
    return float(error @ np.linalg.solve(covariance[-1], error))


def nees_99_interval(trial_count: int) -> tuple[float, float]:
    """Wilson-Hilferty approximation for the mean of 3D final-pose NEES."""
    dof = 3 * trial_count
    z = NormalDist().inv_cdf(0.995)
    def endpoint(sign: int) -> float:
        return dof * (1 - 2 / (9 * dof) + sign * z * math.sqrt(2 / (9 * dof))) ** 3 / trial_count
    return endpoint(-1), endpoint(1)


def score_trials(seeds: range, *, duration: float = 60.0) -> dict:
    odometry_errors = []
    fusion_errors = []
    nees = []
    bad_nees = []
    for seed in seeds:
        odometry = run_trial(seed=seed, duration=duration, mode="odometry")
        fusion = run_trial(seed=seed, duration=duration, mode="markers")
        wrong = run_trial(seed=seed, duration=duration, mode="markers",
                          reported_noise_scale=0.01)
        odometry_errors.append(position_rmse(odometry.truth, odometry.estimate))
        fusion_errors.append(position_rmse(fusion.truth, fusion.estimate))
        nees.append(final_nees(fusion.truth, fusion.estimate, fusion.covariance))
        bad_nees.append(final_nees(wrong.truth, wrong.estimate, wrong.covariance))
    count = len(odometry_errors)
    if count == 0:
        raise ValueError("at least one seed is required")
    band = nees_99_interval(count)
    baseline = float(np.median(odometry_errors))
    fused = float(np.median(fusion_errors))
    mean_nees = float(np.mean(nees))
    wrong_mean_nees = float(np.mean(bad_nees))
    return {"seeds": count, "duration_s": duration,
            "odometry_median_rmse_m": baseline,
            "fusion_median_rmse_m": fused,
            "rmse_ratio": fused / baseline,
            "mean_final_nees": mean_nees,
            "wrong_noise_mean_final_nees": wrong_mean_nees,
            "nees_99_interval": band,
            "accuracy_pass": fused <= 0.8 * baseline,
            "calibration_pass": band[0] <= mean_nees <= band[1],
            "wrong_noise_rejected": not band[0] <= wrong_mean_nees <= band[1]}
