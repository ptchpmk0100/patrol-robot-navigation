"""Emergency-stop measurement (ticket 24): distance and time from the trigger to standstill, from ground-truth poses only.

Two events are measured, because a stack that re-plans around an obstacle brakes first and then drives on:
  first halt  = the first instant from which the robot's speed (0.1 s baseline) stays below HALT_SPEED (0.05 m/s) for HALT_WINDOW_S (0.2 s):
                the braking reaction;
  standstill  = the first instant from which the speed stays below STILL_SPEED (0.02 m/s) for STILL_WINDOW_S (1.0 s): the robot has stopped
                and stays stopped.
Distance = path length travelled between the trigger and that instant. The pass rule of check-estop uses the standstill.
"""
import math

import numpy as np

STILL_SPEED = 0.02
STILL_WINDOW_S = 1.0
HALT_SPEED = 0.05
HALT_WINDOW_S = 0.2


def _speeds(after):
    ts = [p[0] for p in after]
    speed, k = [], 0
    for p in after:                                         # speed over a 0.1 s baseline (position noise in the record is micrometres)
        while k < len(after) - 1 and ts[k] < p[0] + 0.1:
            k += 1
        speed.append(math.dist(p[1:], after[k][1:]) / (ts[k] - p[0]) if ts[k] > p[0] else None)
    return ts, speed


def _first_still(after, ts, speed, limit, window_s):
    """Index of the first sample from which the speed stays below `limit` for `window_s`, or None."""
    for i, p in enumerate(after):
        if speed[i] is None or p[0] + window_s > ts[-1]:
            return None                                     # the record ends before a full window fits
        window = [v for v, t in zip(speed[i:], ts[i:]) if t <= p[0] + window_s and v is not None]
        if window and max(window) < limit:
            return i
    return None


def measure_stop(poses, trigger_t):
    """poses: [(t, x, y)] sorted by time. Returns {"stop_distance_m", "stop_time_s", "standstill_t", "standstill_xy"} for the standstill,
    plus "first_halt_distance_m" and "first_halt_time_s" (None if the robot never halted); {"error": ...} when there is no standstill
    (the first-halt numbers are still included)."""
    after = [p for p in poses if p[0] >= trigger_t]
    if len(after) < 3:
        return {"error": "no poses after the trigger"}
    ts, speed = _speeds(after)

    def path_to(i):
        return sum(math.dist(a[1:], b[1:]) for a, b in zip(after[:i + 1], after[1:i + 1]))

    h = _first_still(after, ts, speed, HALT_SPEED, HALT_WINDOW_S)
    out = {"first_halt_distance_m": path_to(h) if h is not None else None, "first_halt_time_s": after[h][0] - trigger_t if h is not None else None}
    i = _first_still(after, ts, speed, STILL_SPEED, STILL_WINDOW_S)
    if i is None:
        return {**out, "error": "the robot did not come to a standstill"}
    return {**out, "stop_distance_m": path_to(i), "stop_time_s": after[i][0] - trigger_t, "standstill_t": after[i][0], "standstill_xy": [after[i][1], after[i][2]]}


def min_clearance_to_box(poses, centre, size, robot_half):
    """Smallest distance between the robot's footprint and an axis-aligned box over a trajectory. poses: [(x, y, yaw)];
    centre, size: of the box; robot_half: (half length, half width) of the robot. 0.0 means touching or overlapping."""
    hl, hw = robot_half
    step = 0.02
    n_l, n_w = max(2, round(2 * hl / step) + 1), max(2, round(2 * hw / step) + 1)
    xs, ys = np.linspace(-hl, hl, n_l), np.linspace(-hw, hw, n_w)
    edge = np.concatenate([np.stack([xs, np.full_like(xs, -hw)], 1), np.stack([xs, np.full_like(xs, hw)], 1),
                           np.stack([np.full_like(ys, -hl), ys], 1), np.stack([np.full_like(ys, hl), ys], 1)])
    cx, cy = centre
    hx, hy = size[0] / 2, size[1] / 2
    best = math.inf
    for x, y, yaw in poses:
        c, s = math.cos(yaw), math.sin(yaw)
        px = x + c * edge[:, 0] - s * edge[:, 1]
        py = y + s * edge[:, 0] + c * edge[:, 1]
        dx = np.maximum(np.abs(px - cx) - hx, 0.0)
        dy = np.maximum(np.abs(py - cy) - hy, 0.0)
        best = min(best, float(np.hypot(dx, dy).min()))
        if best == 0.0:
            return 0.0
    return best


def clearances(t, x, y, yaw, trigger_t, halt_t, centre, size, robot_half):
    """(clearance at the first halt, smallest clearance from the trigger to the end of the record) between the robot's footprint and the
    obstacle that appeared. The first is the braking margin; the second also covers the avoidance manoeuvre after the stop."""
    t = np.asarray(t, float)
    poses = list(zip(np.asarray(x, float), np.asarray(y, float), np.asarray(yaw, float)))
    i = int(np.abs(t - halt_t).argmin())
    at_halt = min_clearance_to_box([poses[i]], centre, size, robot_half)
    after = [p for p, ts in zip(poses, t) if ts >= trigger_t]
    return at_halt, min_clearance_to_box(after, centre, size, robot_half)
