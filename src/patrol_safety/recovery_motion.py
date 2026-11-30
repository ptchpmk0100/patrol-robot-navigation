"""Pure velocity selection for localization recovery."""

import math

import numpy as np


CLEAR_M = 0.70
SPIN_RATE = 0.6


def recovery_velocity(phase_s, ranges, angles, spin_rate=SPIN_RATE):
    """Return linear and angular recovery velocity for a base-frame scan."""
    scan_ranges = np.asarray(ranges, dtype=float)
    scan_angles = np.asarray(angles, dtype=float)
    valid = np.isfinite(scan_ranges) & (scan_ranges > 0.0) & np.isfinite(scan_angles)
    scan_ranges = scan_ranges[valid]
    scan_angles = scan_angles[valid]

    front = np.abs(np.arctan2(np.sin(scan_angles), np.cos(scan_angles))) < 0.5
    rear_distance = np.abs(np.arctan2(np.sin(scan_angles - math.pi), np.cos(scan_angles - math.pi)))
    rear = rear_distance < 0.5
    front_min = float(scan_ranges[front].min()) if front.any() else math.inf
    rear_min = float(scan_ranges[rear].min()) if rear.any() else math.inf

    if scan_ranges.size:
        nearest_index = int(np.argmin(scan_ranges))
        nearest_range = float(scan_ranges[nearest_index])
        if nearest_range < CLEAR_M:
            if front_min < CLEAR_M and rear_min < CLEAR_M:
                return 0.0, spin_rate
            v = 0.15 if front_min > rear_min else -0.15
            nearest_y = nearest_range * math.sin(float(scan_angles[nearest_index]))
            w = -0.1 * float(np.sign(nearest_y)) * float(np.sign(v))
            return v, w

    phase = phase_s % 20.0
    if phase < 12.0:
        return 0.0, spin_rate
    if phase < 16.0 and front_min > 1.5 and front.any():
        return 0.25, 0.0
    return 0.0, 0.0
