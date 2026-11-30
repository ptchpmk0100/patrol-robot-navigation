"""Pure velocity selection for localization recovery."""

import math

import numpy as np


TURN_M = 0.64
STOP_M = 0.60
FLIP_MARGIN_M = 0.10
SPIN_RATE = 0.6


def recovery_velocity(phase_s, ranges, angles, spin_rate=SPIN_RATE, direction=0):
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
        if nearest_range < TURN_M:
            if front_min < STOP_M and rear_min < STOP_M:
                return 0.0, spin_rate, 0
            if direction == 0:
                direction = 1 if front_min > rear_min else -1
            else:
                driven_min, other_min = (front_min, rear_min) if direction > 0 else (rear_min, front_min)
                if driven_min < STOP_M and other_min - driven_min > FLIP_MARGIN_M:
                    direction = -direction
            v = 0.15 * direction
            nearest_y = nearest_range * math.sin(float(scan_angles[nearest_index]))
            w = -0.1 * float(np.sign(nearest_y)) * direction
            return v, w, direction

    phase = phase_s % 20.0
    if phase < 12.0:
        return 0.0, spin_rate, 0
    if phase < 16.0 and front_min > 1.5 and front.any():
        return 0.25, 0.0, 0
    return 0.0, 0.0, 0
