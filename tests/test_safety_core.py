"""Ticket 37: stop-distance check and watchdog logic, worked out by hand."""
import pytest

from patrol_safety.stop_distance import check_config, check_zone, needed_stop_distance
from patrol_safety.watchdog_core import Watchdog


def test_needed_distance_is_braking_plus_latency_travel():
    assert needed_stop_distance(0.6, 1.5, 0.6) == pytest.approx(0.12 + 0.36)        # 0.36 / 3.0 + 0.36
    assert needed_stop_distance(0.0, 1.5) == 0.0


def test_zone_must_cover_the_need_plus_the_margin():
    ok = check_zone(0.6, 1.2, 1.5)                          # zone 0.72 m >= 0.48 + 0.10
    assert ok.ok and ok.zone_m == pytest.approx(0.72)
    short = check_zone(0.6, 0.8, 1.5)                       # zone 0.48 m < 0.58
    assert not short.ok and "TOO SHORT" in short.line()


def params(tbc, speed=0.6, decel=-1.5, enabled=True):
    return {"collision_monitor": {"ros__parameters": {"polygons": ["A"], "A": {"action_type": "approach", "time_before_collision": tbc, "enabled": enabled}}},
            "velocity_smoother": {"ros__parameters": {"max_decel": [decel, 0.0, -2.5], "max_velocity": [0.7, 0, 1.2]}},
            "controller_server": {"ros__parameters": {"FollowPath": {"desired_linear_vel": speed}}}}


def test_check_config_reads_the_stack_parameters_and_fails_a_shortened_zone():
    assert all(c.ok for c in check_config(params(1.2)))
    assert not any(c.ok for c in check_config(params(0.4)))                  # the mutant: a much shorter zone
    assert not any(c.ok for c in check_config(params(1.2, decel=-0.3)))      # a weaker brake needs a longer zone
    with pytest.raises(ValueError):
        check_config(params(1.2, enabled=False))


def feed(w, t, procs=("ctl", "amcl"), scan=None, last_scan=None):
    return w.update(t, set(procs), {"scan": last_scan if last_scan is not None else t - 0.1})


def test_a_dead_process_stops_the_robot_for_good():
    w = Watchdog(["ctl", "amcl"], {"scan": 1.0})
    assert feed(w, 0.0) == "ok"
    assert feed(w, 1.0, procs=("amcl",)) == "ok"                    # missing, still inside the grace
    assert feed(w, 1.4, procs=("amcl",)) == "node_dead"
    assert feed(w, 5.0, procs=("ctl", "amcl")) == "node_dead"        # a hard fault does not release itself
    assert [e["event"] for e in w.events] == ["node_dead", "state"]
    assert w.events[0]["name"] == "ctl"


def test_a_short_process_blip_is_not_a_death():
    w = Watchdog(["ctl"], {})
    feed(w, 0.0, procs=("ctl",))
    assert feed(w, 0.1, procs=()) == "ok"
    assert feed(w, 0.2, procs=("ctl",)) == "ok"


def test_a_sensor_gap_pauses_and_resumes_a_second_after_the_data_returns():
    w = Watchdog(["ctl"], {"scan": 1.0}, resume_after_s=1.0)
    assert feed(w, 10.0, procs=("ctl",), last_scan=9.9) == "ok"
    assert feed(w, 11.5, procs=("ctl",), last_scan=9.9) == "sensor_gap"      # 1.6 s old
    assert feed(w, 16.0, procs=("ctl",), last_scan=9.9) == "sensor_gap"      # a five second gap and more: still paused, not dead
    assert feed(w, 16.1, procs=("ctl",), last_scan=16.1) == "sensor_gap"     # fresh again, not yet a second
    assert feed(w, 17.2, procs=("ctl",), last_scan=17.1) == "ok"
    assert [e["to"] for e in w.events if e["event"] == "state"] == ["sensor_gap", "ok"]


def test_a_stream_that_never_arrived_counts_as_stale():
    w = Watchdog(["ctl"], {"scan": 1.0})
    assert w.update(0.0, {"ctl"}, {"scan": None}) == "sensor_gap"


def test_hit_ratio_counts_endpoints_on_or_next_to_walls_and_misses_outside():
    import numpy as np
    from patrol_safety.hit_ratio import hit_ratio, occupied_dilated
    grid = np.zeros((10, 10), dtype=np.int16)
    grid[:, 5] = 100                                            # a wall in column 5 (x from 0.5 to 0.6 at 0.1 m per cell, origin 0)
    d = occupied_dilated(grid, 1)
    assert d[:, 4].all() and d[:, 5].all() and d[:, 6].all() and not d[:, 3].any() and not d[:, 7].any()
    pts = np.array([[0.55, 0.5],      # on the wall
                    [0.43, 0.5],      # next to it (column 4)
                    [0.25, 0.5],      # two cells away: a miss
                    [5.0, 5.0]])      # outside the map: a miss
    assert hit_ratio(d, 0.1, 0.0, 0.0, pts) == 0.5
    assert hit_ratio(d, 0.1, 0.0, 0.0, np.zeros((0, 2))) is None


def test_a_process_that_has_not_started_yet_is_not_dead():
    w = Watchdog(["ctl"], {})
    assert feed(w, 0.0, procs=()) == "ok"
    assert feed(w, 30.0, procs=()) == "ok"                      # the stack is still starting
    assert feed(w, 31.0, procs=("ctl",)) == "ok"
    assert feed(w, 40.0, procs=()) == "ok"
    assert feed(w, 40.5, procs=()) == "node_dead"               # seen once, now gone
