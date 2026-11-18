"""Emergency-stop measurement (ticket 24): distance and time from the trigger to standstill, from ground-truth poses only.

Two events are measured, because a stack that re-plans around an obstacle brakes first and then drives on:
  first halt  = the first instant from which the robot's speed (0.1 s baseline) stays below HALT_SPEED (0.05 m/s) for HALT_WINDOW_S (0.2 s):
                the braking reaction;
  standstill  = the first instant from which the speed stays below STILL_SPEED (0.02 m/s) for STILL_WINDOW_S (1.0 s): the robot has stopped
                and stays stopped.
Distance = path length travelled between the trigger and that instant. The pass rule of check-estop uses the standstill.
"""
import math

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
