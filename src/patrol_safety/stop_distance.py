"""Stop-distance check (ticket 37): is the collision monitor's approach zone long enough for the speed and deceleration of the stack?

The monitor slows the robot when a scan point lies inside the footprint swept for `time_before_collision` seconds at the current command, so
the distance it protects at speed v is  zone(v) = v * time_before_collision  (beyond the front edge of the footprint). The robot needs
needed(v) = v^2 / (2 a) + v * latency  to stand still (a = the velocity smoother's deceleration, latency = detection, command chain and one controller
cycle, 0.6 s as stated in tools/check_estop.py) plus a margin. The check passes at speed v only if zone(v) >= needed(v) + margin.
"""
import json
from dataclasses import dataclass

DEFAULT_LATENCY_S = 0.6
DEFAULT_MARGIN_M = 0.10


@dataclass
class StopZoneCheck:
    speed: float
    zone_m: float
    needed_m: float
    margin_m: float
    ok: bool

    def line(self):
        return (f"at {self.speed:.2f} m/s the zone protects {self.zone_m:.2f} m, stopping needs {self.needed_m:.2f} m + {self.margin_m:.2f} m margin: "
                f"{'ok' if self.ok else 'TOO SHORT'}")


def needed_stop_distance(speed, decel, latency_s=DEFAULT_LATENCY_S):
    return speed * speed / (2.0 * decel) + speed * latency_s


def check_zone(speed, time_before_collision_s, decel, latency_s=DEFAULT_LATENCY_S, margin_m=DEFAULT_MARGIN_M):
    zone = speed * time_before_collision_s
    need = needed_stop_distance(speed, decel, latency_s)
    return StopZoneCheck(speed, zone, need, margin_m, zone >= need + margin_m)


def check_config(params, speeds=None, latency_s=DEFAULT_LATENCY_S, margin_m=DEFAULT_MARGIN_M):
    """params: the parsed nav2_patrol.yaml. Checks the configured approach zone against the controller's top speed (default) or the given speeds,
    with the velocity smoother's maximum deceleration. Returns a list of StopZoneCheck."""
    cm = params["collision_monitor"]["ros__parameters"]
    approach = [cm[name] for name in cm.get("polygons", []) if cm[name].get("action_type") == "approach" and cm[name].get("enabled", True)]
    if not approach:
        raise ValueError("no enabled approach polygon in the collision monitor configuration")
    tbc = min(p["time_before_collision"] for p in approach)
    decel = abs(params["velocity_smoother"]["ros__parameters"]["max_decel"][0])
    if speeds is None:
        v_top = params["controller_server"]["ros__parameters"]["FollowPath"].get("desired_linear_vel")
        v_top = v_top if v_top is not None else params["velocity_smoother"]["ros__parameters"]["max_velocity"][0]
        speeds = [v_top]
    return [check_zone(v, tbc, decel, latency_s, margin_m) for v in speeds]
