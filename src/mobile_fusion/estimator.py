"""Localization updates consume measurements, with no simulator access."""

import math

import numpy as np


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def marker_update(pose: np.ndarray, covariance: np.ndarray, marker: np.ndarray,
                  measured_range: float, measured_bearing: float,
                  measurement_covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx, dy = marker - pose[:2]
    q = dx * dx + dy * dy
    distance = math.sqrt(q)
    predicted = np.array([distance, wrap(math.atan2(dy, dx) - pose[2])])
    jacobian = np.array([[-dx / distance, -dy / distance, 0],
                         [dy / q, -dx / q, -1]])
    residual = np.array([measured_range - predicted[0],
                         wrap(measured_bearing - predicted[1])])
    innovation_covariance = jacobian @ covariance @ jacobian.T + measurement_covariance
    gain = np.linalg.solve(innovation_covariance, jacobian @ covariance).T
    updated = pose + gain @ residual
    updated[2] = wrap(float(updated[2]))
    remainder = np.eye(3) - gain @ jacobian
    posterior = remainder @ covariance @ remainder.T + gain @ measurement_covariance @ gain.T
    return updated, posterior
