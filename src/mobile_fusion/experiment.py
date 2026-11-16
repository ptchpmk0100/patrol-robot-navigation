"""Deterministic physical rollout and the first localization baseline."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from mobile_fusion.estimator import marker_update
from mobile_fusion.world import MARKERS, Rover, TRACK_WIDTH, WHEEL_RADIUS


SAMPLE_PERIOD = 0.05


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class Trial:
    truth: np.ndarray
    estimate: np.ndarray
    timestamps: np.ndarray
    covariance: np.ndarray | None = None
    marker_updates: np.ndarray | None = None


def _command(time_s: float) -> tuple[float, float]:
    # Four sides of a room-scale loop, with turns at each corner.
    return (-2.0, 2.0) if (time_s % 14.0) >= 11.0 else (2.0, 2.0)


def run_trial(*, seed: int, duration: float = 60.0, mode: str = "odometry",
              reported_noise_scale: float = 1.0) -> Trial:
    if mode not in {"odometry", "imu", "markers"}:
        raise ValueError(f"unsupported estimator: {mode}")
    if reported_noise_scale <= 0 or not np.isfinite(reported_noise_scale):
        raise ValueError("reported noise scale must be finite and positive")
    steps = round(duration / SAMPLE_PERIOD)
    if steps <= 0 or not np.isclose(steps * SAMPLE_PERIOD, duration):
        raise ValueError("duration must be a positive multiple of the sampling period")
    rng = np.random.default_rng(seed)
    rover = Rover()
    previous_wheels = rover.truth().wheel_angles
    pose = rover.truth().pose.copy()
    true_path = [pose.copy()]
    estimated_path = [pose.copy()]
    covariance = np.diag([1e-4, 1e-4, 1e-4]) * reported_noise_scale
    covariances = [covariance.copy()]
    marker_counts = [0]
    for step in range(steps):
        left, right = _command(step * SAMPLE_PERIOD)
        rover.drive(left=left, right=right, seconds=SAMPLE_PERIOD)
        state = rover.truth()
        # Encoder error is sampled once per sensor frame. The estimator receives
        # only this measurement, while the evaluator retains MuJoCo's qpos.
        delta_wheels = state.wheel_angles - previous_wheels + rng.normal(0, 0.005, 2)
        previous_wheels = state.wheel_angles
        distance = WHEEL_RADIUS * float(delta_wheels.sum()) / 2
        heading_delta = WHEEL_RADIUS * float(delta_wheels[1] - delta_wheels[0]) / TRACK_WIDTH
        if mode in {"imu", "markers"}:
            heading_delta = (state.yaw_rate + rng.normal(0, 0.01)) * SAMPLE_PERIOD
        midpoint = pose[2] + heading_delta / 2
        jacobian = np.eye(3)
        jacobian[0, 2] = -distance * math.sin(midpoint)
        jacobian[1, 2] = distance * math.cos(midpoint)
        covariance = (jacobian @ covariance @ jacobian.T
                      + np.diag([2e-6, 2e-6, 2e-6]) * reported_noise_scale)
        pose[0] += distance * math.cos(pose[2] + heading_delta / 2)
        pose[1] += distance * math.sin(pose[2] + heading_delta / 2)
        pose[2] = wrap(float(pose[2] + heading_delta))
        marker_count = 0
        if mode == "markers" and (step + 1) % 5 == 0 and not 22.0 <= state.time < 32.0:
            for marker in MARKERS:
                relative = marker - state.pose[:2]
                true_range = float(np.linalg.norm(relative))
                if true_range >= 3.5:
                    continue
                measured_range = true_range + rng.normal(0, 0.025)
                measured_bearing = wrap(math.atan2(relative[1], relative[0]) - state.pose[2]
                                        + rng.normal(0, 0.015))
                pose, covariance = marker_update(
                    pose, covariance, marker, measured_range, measured_bearing,
                    np.diag([0.025 ** 2, 0.015 ** 2]) * reported_noise_scale)
                marker_count += 1
        true_path.append(state.pose.copy())
        estimated_path.append(pose.copy())
        covariances.append(covariance.copy())
        marker_counts.append(marker_count)
    return Trial(np.asarray(true_path), np.asarray(estimated_path),
                 np.arange(steps + 1) * SAMPLE_PERIOD, np.asarray(covariances),
                 np.asarray(marker_counts))
