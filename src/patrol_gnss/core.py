"""Pure, ROS-independent GNSS helpers."""

import math
from collections import deque

METRES_PER_DEGREE = 111_319.49079327357
GNSS_HORIZONTAL_NOISE_M = 1.0

# Proposed limits fixed for owner review before any scored campus run.
PROPOSED_LIMITS = {
    "outside_p95_m": 1.5,
    "outside_max_m": 3.0,
    "inside_max_m": 4.0,
    "recovery_error_m": 1.5,
    "recovery_time_s": 10.0,
    "recovery_hold_s": 2.0,
}
MIN_MATCHED_SAMPLES = 20
MAX_ESTIMATE_ENDPOINT_LAG_S = 2.0
MAX_ESTIMATE_GAP_S = 2.0
MAX_GNSS_GAP_OUTSIDE_S = 2.0
# The simulated receiver needs this long (sim time) for its first fix. A fix that
# reaches navsat_transform while it is still starting is converted before the datum
# applies, which put the map estimate about 4,000 km off.
FIRST_FIX_DELAY_S = 2.0


def configured_localization(layout):
    """Return filter start state and NavSat datum from one campus layout."""
    x, y, yaw = map(float, layout["robot_spawn"])
    coordinates = layout["spherical_coordinates"]
    if coordinates["frame"] != "ENU":
        raise ValueError("campus localization requires an ENU layout")
    heading = math.radians(float(coordinates["heading_deg"]))
    return {
        "initial_state": [x, y, 0.0, 0.0, 0.0, yaw] + [0.0] * 9,
        "datum": [float(coordinates["latitude_deg"]), float(coordinates["longitude_deg"]), heading],
    }


def configured_fix_covariance(existing):
    """Apply the configured horizontal sensor variance to a NavSat covariance."""
    covariance = list(existing)
    covariance[0] = GNSS_HORIZONTAL_NOISE_M ** 2
    covariance[4] = GNSS_HORIZONTAL_NOISE_M ** 2
    return covariance, 2  # sensor_msgs/NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN


def position_at_timestamp(timestamp, samples):
    """Interpolate a position only when timestamped samples bracket it."""
    if not samples or timestamp < samples[0]["t"] or timestamp > samples[-1]["t"]:
        return None
    if timestamp == samples[-1]["t"]:
        return samples[-1]["x"], samples[-1]["y"]
    for a, b in zip(samples, samples[1:]):
        if a["t"] <= timestamp <= b["t"] and b["t"] > a["t"]:
            u = (timestamp - a["t"]) / (b["t"] - a["t"])
            return a["x"] + u * (b["x"] - a["x"]), a["y"] + u * (b["y"] - a["y"])
    return None


def metres_to_degrees(metres: float) -> float:
    """Convert Gazebo NavSat horizontal noise from metres to degrees."""
    return float(metres) / METRES_PER_DEGREE


def point_in_polygon(point, polygon) -> bool:
    """Return true for points inside or on the boundary of a polygon."""
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
        if abs(cross) <= 1e-12 and min(a[0], b[0]) <= x <= max(a[0], b[0]) and min(a[1], b[1]) <= y <= max(a[1], b[1]):
            return True
        if (a[1] > y) != (b[1] > y):
            crossing_x = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if crossing_x > x:
                inside = not inside
    return inside


def dropout_zone_at(point, zones):
    """Return the containing dropout-zone name, or ``None`` outside all zones."""
    for zone in zones:
        if point_in_polygon(point, zone["polygon"]):
            return zone["name"]
    return None


class DropoutGate:
    """Decide each GNSS fix from where the robot was at the fix's own stamp.

    A fix waits until a pose at or after its stamp has arrived. Both methods
    return the fixes that can now be decided, as ``(fix, zone)`` pairs: ``None``
    means outside every zone (forward it), anything else means withhold it.
    """

    NO_POSE = "no_pose"
    NO_FIX_YET = "no_fix_yet"
    STARTUP = (NO_POSE, NO_FIX_YET)

    def __init__(self, zones, history=1024, first_fix_s=FIRST_FIX_DELAY_S):
        self.zones = zones
        self.first_fix_s = first_fix_s
        self._poses = deque(maxlen=history)
        self._pending = deque()

    def add_pose(self, t, x, y):
        self._poses.append({"t": t, "x": x, "y": y})
        return self._decide()

    def add_fix(self, t, fix):
        self._pending.append((t, fix))
        return self._decide()

    def _decide(self):
        decided = []
        while self._pending and self._poses and self._pending[0][0] <= self._poses[-1]["t"]:
            t, fix = self._pending.popleft()
            position = position_at_timestamp(t, list(self._poses))
            if t < self.first_fix_s:
                zone = self.NO_FIX_YET
            else:
                zone = self.NO_POSE if position is None else dropout_zone_at(position, self.zones)
            decided.append((fix, zone))
        return decided


def gnss_outage_failures(topic, stamps, zone_timeline, max_gap_s=MAX_GNSS_GAP_OUTSIDE_S):
    """Report a GNSS topic that went quiet while the robot was outside every zone.

    ``zone_timeline`` is ``[(t, inside_a_zone)]`` along the drive. Each outside
    stretch, including the one after a zone exit, may be silent for at most
    ``max_gap_s``.
    """
    ordered = sorted(stamps)
    heard, cursor, quiet_since = None, 0, None
    for t, inside in zone_timeline:
        while cursor < len(ordered) and ordered[cursor] <= t:
            heard, cursor = ordered[cursor], cursor + 1
        if inside:
            quiet_since = None
            continue
        quiet_since = t if quiet_since is None else quiet_since
        if t - (quiet_since if heard is None else max(quiet_since, heard)) > max_gap_s:
            return [f"{topic} was silent for more than {max_gap_s} s outside dropout zones (at sim t={t:.1f})"]
    return []


def route_window(samples, start, end, margin_s=0.0):
    """Keep only the samples of the drive itself, so waiting time cannot dilute a score."""
    return [row for row in samples if start - margin_s <= row["t"] <= end + margin_s]


def _recovery_time(matched, exit_t):
    """Seconds after a zone exit until the error is back within bounds and stays there."""
    held_since = None
    for row in matched:
        if row["t"] < exit_t:
            continue
        if row["zone"] is not None:
            return None
        if row["error"] > PROPOSED_LIMITS["recovery_error_m"]:
            held_since = None
        else:
            held_since = row["t"] if held_since is None else held_since
            if row["t"] - held_since >= PROPOSED_LIMITS["recovery_hold_s"]:
                recovered = held_since - exit_t
                return recovered if recovered <= PROPOSED_LIMITS["recovery_time_s"] else None
        if held_since is None and row["t"] > exit_t + PROPOSED_LIMITS["recovery_time_s"]:
            return None
    return None


def mutant_offset_estimates(estimates, offset_m):
    """Return the scored-mode negative control with a fixed eastward offset."""
    return [{**row, "x": row["x"] + float(offset_m)} for row in estimates]


def _percentile_95(values):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _interpolated_estimate(t, estimates, start):
    i = start
    while i + 1 < len(estimates) and estimates[i + 1]["t"] < t:
        i += 1
    if i + 1 >= len(estimates) or not (estimates[i]["t"] <= t <= estimates[i + 1]["t"]):
        return None, i
    a, b = estimates[i], estimates[i + 1]
    if b["t"] == a["t"]:
        return None, i
    u = (t - a["t"]) / (b["t"] - a["t"])
    return (a["x"] + u * (b["x"] - a["x"]), a["y"] + u * (b["y"] - a["y"])), i


def score_run(truth_samples, estimate_samples, zones):
    """Score timestamped map-frame positions against the proposed GNSS limits.

    This pure function is for scored mode only. Smoke mode must not call it or
    expose any error statistic against simulator truth.
    """
    failures = []
    for name, samples in (("truth", truth_samples), ("estimate", estimate_samples)):
        if any(not all(math.isfinite(float(row[key])) for key in ("t", "x", "y")) for row in samples):
            failures.append(f"{name} contained non-finite samples")
        if any(b["t"] <= a["t"] for a, b in zip(samples, samples[1:])):
            failures.append(f"{name} timestamps were not strictly increasing")
    truth = sorted(truth_samples, key=lambda row: row["t"])
    estimate = sorted(estimate_samples, key=lambda row: row["t"])
    if len(truth) < MIN_MATCHED_SAMPLES or len(estimate) < MIN_MATCHED_SAMPLES:
        failures.append(f"too few samples (truth={len(truth)}, estimate={len(estimate)}, need {MIN_MATCHED_SAMPLES})")
    if not truth or not estimate:
        return {"pass": False, "proposed": True, "limits": dict(PROPOSED_LIMITS), "metrics": {}, "failures": failures}
    if estimate[0]["t"] - truth[0]["t"] > MAX_ESTIMATE_ENDPOINT_LAG_S:
        failures.append("estimate started publishing too late")
    if truth[-1]["t"] - estimate[-1]["t"] > MAX_ESTIMATE_ENDPOINT_LAG_S:
        failures.append("estimate stopped publishing before the route ended")
    if any(b["t"] - a["t"] > MAX_ESTIMATE_GAP_S for a, b in zip(estimate, estimate[1:])):
        failures.append("estimate publishing gap exceeded 2.0 s")

    matched = []
    cursor = 0
    for row in truth:
        xy, cursor = _interpolated_estimate(row["t"], estimate, cursor)
        if xy is None:
            continue
        error = math.dist((row["x"], row["y"]), xy)
        matched.append({"t": row["t"], "error": error,
                        "zone": dropout_zone_at((row["x"], row["y"]), zones)})
    if len(matched) < MIN_MATCHED_SAMPLES:
        failures.append(f"too few matched samples ({len(matched)}, need {MIN_MATCHED_SAMPLES})")

    outside = [row["error"] for row in matched if row["zone"] is None]
    inside = [row["error"] for row in matched if row["zone"] is not None]
    metrics = {"matched_samples": len(matched)}
    if outside:
        metrics["outside_p95_m"] = _percentile_95(outside)
        metrics["outside_max_m"] = max(outside)
        if metrics["outside_p95_m"] > PROPOSED_LIMITS["outside_p95_m"]:
            failures.append("outside dropout proposed 95th-percentile limit exceeded")
        if metrics["outside_max_m"] > PROPOSED_LIMITS["outside_max_m"]:
            failures.append("outside dropout proposed maximum limit exceeded")
    else:
        failures.append("no matched samples outside dropout zones")
    if inside:
        metrics["inside_max_m"] = max(inside)
        if metrics["inside_max_m"] > PROPOSED_LIMITS["inside_max_m"]:
            failures.append("inside dropout proposed maximum limit exceeded")
    else:
        failures.append("no matched samples inside dropout zones")

    exits = []
    previous = None
    for row in matched:
        if previous is not None and previous["zone"] is not None and row["zone"] is None:
            exits.append((previous["zone"], row["t"]))
        previous = row
    recovery = []
    for zone, exit_t in exits:
        time_s = _recovery_time(matched, exit_t)
        if time_s is None:
            failures.append(f"recovery after {zone} exceeded proposed 10.0 s limit")
        else:
            recovery.append({"zone": zone, "time_s": time_s})
    if not exits:
        failures.append("no completed dropout-zone traversal")
    metrics["recoveries"] = recovery
    return {"pass": not failures, "proposed": True, "limits": dict(PROPOSED_LIMITS),
            "metrics": metrics, "failures": failures}


