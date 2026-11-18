"""Emergency-stop measurement (ticket 24): hand-made straight-line stops."""
import pytest

from patrol_eval.estop import measure_stop

DT = 0.02


def drive_then_brake(v0, decel, t_before=2.0, t_after=4.0):
    """x(t): constant v0 until t_before, then constant deceleration to rest, then standing."""
    pts, x, v, t = [], 0.0, v0, 0.0
    while t < t_before + t_after:
        pts.append((round(t, 4), x, 0.0))
        if t >= t_before:
            v = max(0.0, v - decel * DT)
        x += v * DT
        t += DT
    return pts


def test_stop_distance_and_time_of_a_constant_deceleration():
    r = measure_stop(drive_then_brake(0.6, 1.5), trigger_t=2.0)
    assert r["stop_distance_m"] == pytest.approx(0.6 ** 2 / (2 * 1.5), abs=0.03)      # 0.12 m (standstill is found up to 2 cm early)
    assert r["stop_time_s"] == pytest.approx(0.6 / 1.5, abs=0.1)                      # 0.4 s


def test_a_robot_still_moving_at_the_end_of_the_record_did_not_stop():
    pts = [(i * DT, i * DT * 0.5, 0.0) for i in range(400)]
    assert "error" in measure_stop(pts, trigger_t=2.0)


def test_a_robot_already_standing_at_the_trigger_stops_in_zero_distance():
    pts = [(i * DT, 1.0, 0.0) for i in range(400)]
    r = measure_stop(pts, trigger_t=2.0)
    assert r["stop_distance_m"] == 0.0 and r["stop_time_s"] == pytest.approx(0.0, abs=0.001)


def test_no_poses_after_the_trigger():
    assert "error" in measure_stop([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0)], trigger_t=5.0)


def brake_pause_drive_on(v0=0.6, decel=1.5, pause_s=0.5, t_before=2.0, t_after=5.0):
    """Brakes to rest, waits pause_s, then drives on at 0.3 m/s (a planner that re-plans around the obstacle)."""
    pts, x, v, t = [], 0.0, v0, 0.0
    t_rest = t_before + v0 / decel
    while t < t_before + t_after:
        pts.append((round(t, 4), x, 0.0))
        if t < t_before:
            v = v0
        elif t < t_rest:
            v = max(0.0, v - decel * DT)
        elif t < t_rest + pause_s:
            v = 0.0
        else:
            v = 0.3
        x += v * DT
        t += DT
    return pts


def test_the_first_halt_is_reported_even_if_the_robot_drives_on_again():
    r = measure_stop(brake_pause_drive_on(), trigger_t=2.0)
    assert r["first_halt_distance_m"] == pytest.approx(0.12, abs=0.04)                 # braking distance, as in the clean stop
    assert r["first_halt_time_s"] == pytest.approx(0.4, abs=0.15)
    assert "error" in r and "stop_distance_m" not in r        # the 0.5 s pause is no standstill: it drove on and never stopped again


def test_a_pause_that_lasts_the_whole_window_is_a_standstill_and_a_halt():
    r = measure_stop(brake_pause_drive_on(pause_s=1.5), trigger_t=2.0)
    assert r["stop_distance_m"] == pytest.approx(0.12, abs=0.04) and r["first_halt_distance_m"] == pytest.approx(0.12, abs=0.04)


def test_the_clean_stop_has_the_same_halt_and_standstill():
    r = measure_stop(drive_then_brake(0.6, 1.5), trigger_t=2.0)
    assert r["first_halt_distance_m"] == pytest.approx(r["stop_distance_m"], abs=0.03)
