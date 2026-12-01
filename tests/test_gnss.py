"""Public seams for the campus GNSS sensor, dropout logic, and scoring."""

import importlib.util
import math
import os
import subprocess
import time
from pathlib import Path

import pytest
import yaml

from patrol_gnss.core import (GNSS_HORIZONTAL_NOISE_M, DropoutGate, configured_fix_covariance,
                              configured_localization, dropout_zone_at, gnss_outage_failures, metres_to_degrees,
                              mutant_offset_estimates, position_at_timestamp, route_window, score_run)
from patrol_worlds import campus

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "ros2_ws/src/patrol_sim"
CHECK_SPEC = importlib.util.spec_from_file_location("check_gnss", ROOT / "tools/check_gnss.py")
check_gnss = importlib.util.module_from_spec(CHECK_SPEC)
CHECK_SPEC.loader.exec_module(check_gnss)


def test_one_metre_horizontal_noise_is_converted_to_degrees_once():
    assert metres_to_degrees(1.0) == pytest.approx(8.983152841195214e-6)


def test_navsat_sensor_exists_only_in_the_generated_campus_world():
    sdf = campus.build_world().sdf
    assert 'filename="gz-sim-navsat-system"' in sdf
    assert '<sensor name="campus_gnss" type="navsat">' in sdf
    assert '<stddev>8.983152841195214e-06</stddev>' in sdf
    assert 'type="navsat"' not in (SIM / "models/patrol_bot/model.sdf").read_text()


def test_forwarded_fix_gets_diagonal_covariance_from_sensor_noise():
    covariance, covariance_type = configured_fix_covariance([0.0] * 9)
    assert GNSS_HORIZONTAL_NOISE_M == 1.0
    assert covariance == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert covariance_type == 2



def test_filter_initial_state_uses_spawn_and_navsat_datum_uses_world_origin():
    layout = campus.load_layout()
    layout["robot_spawn"] = [111.31949079327357, 111.31949079327357, 0.75]
    layout["spherical_coordinates"]["latitude_deg"] = 10.0
    layout["spherical_coordinates"]["longitude_deg"] = 106.0
    layout["spherical_coordinates"]["heading_deg"] = 90.0
    configured = configured_localization(layout)
    assert configured["initial_state"] == [111.31949079327357, 111.31949079327357, 0.0,
                                            0.0, 0.0, 0.75] + [0.0] * 9
    assert configured["datum"] == pytest.approx([10.0, 106.0, math.pi / 2])






def test_dropout_zone_gate_withholds_inside_and_passes_outside():
    zones = [{"name": "shadow", "polygon": [[1, 2], [4, 2], [4, 3], [1, 3]]}]
    assert dropout_zone_at((2.0, 2.5), zones) == "shadow"
    assert dropout_zone_at((1.0, 2.0), zones) == "shadow"
    assert dropout_zone_at((0.99, 2.5), zones) is None






def test_each_check_selects_a_nondefault_ros_domain_in_the_supported_range():
    domains = {check_gnss.ros_domain_id_for(pid) for pid in range(1000, 1101)}
    assert domains == set(range(1, 102))


def test_isolated_ros_environment_keeps_logs_inside_the_run_root():
    run_root = Path("/run/root")
    environment = check_gnss.ros_environment_for_run(1000, run_root)
    assert environment == {
        "ROS_DOMAIN_ID": str(check_gnss.ros_domain_id_for(1000)),
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
        "ROS_LOG_DIR": str(run_root / "ros_logs"),
    }


def test_second_publisher_on_a_relied_on_topic_makes_the_check_refuse():
    expected = {"/wheel/odom": 1, "/imu/data": 1}
    problems = check_gnss.publisher_count_problems(
        {"/wheel/odom": 2, "/imu/data": 1}, expected
    )
    assert problems == ["/wheel/odom has 2 publishers; expected at most 1"]



def test_live_truth_alignment_interpolates_fresh_samples_and_rejects_stale_ones():
    samples = [{"t": 10.0, "x": 1.0, "y": 2.0}, {"t": 12.0, "x": 5.0, "y": 4.0}]
    assert position_at_timestamp(11.0, samples) == pytest.approx((3.0, 3.0))
    assert position_at_timestamp(9.0, samples) is None
    assert position_at_timestamp(13.0, samples) is None









def _synthetic_run():
    truth = [{"t": float(t), "x": float(t), "y": 0.0} for t in range(30)]
    estimate = [{"t": float(t), "x": float(t) + 0.25, "y": 0.0} for t in range(30)]
    zones = [{"name": "shadow", "polygon": [[10, -1], [15, -1], [15, 1], [10, 1]]}]
    return truth, estimate, zones


def test_approved_score_accepts_a_well_tracked_run():
    verdict = score_run(*_synthetic_run())
    assert verdict["approved"] is True
    assert verdict["limits"] == {
        "outside_p95_m": 1.5,
        "outside_max_m": 3.0,
        "inside_max_m": 4.0,
        "recovery_error_m": 1.5,
        "recovery_time_s": 10.0,
        "recovery_hold_s": 2.0,
    }
    assert verdict["pass"] is True


def test_approved_score_rejects_a_five_metre_offset_mutant():
    truth, estimate, zones = _synthetic_run()
    verdict = score_run(truth, mutant_offset_estimates(estimate, 5.0), zones)
    assert verdict["pass"] is False
    assert any("outside" in failure for failure in verdict["failures"])


def test_approved_score_rejects_divergence_inside_a_dropout_zone():
    truth, estimate, zones = _synthetic_run()
    for row in estimate:
        if 10 <= row["t"] <= 15:
            row["y"] = 4.5
    verdict = score_run(truth, estimate, zones)
    assert verdict["pass"] is False
    assert any("inside" in failure for failure in verdict["failures"])


def test_approved_score_rejects_recovery_slower_than_ten_seconds():
    truth, estimate, zones = _synthetic_run()
    for row in estimate:
        if 10 <= row["t"] <= 26:
            row["y"] = 2.0
    verdict = score_run(truth, estimate, zones)
    assert verdict["pass"] is False
    assert any("recovery" in failure for failure in verdict["failures"])


def test_approved_score_rejects_too_few_samples():
    truth, estimate, zones = _synthetic_run()
    verdict = score_run(truth[:5], estimate[:5], zones)
    assert verdict["pass"] is False
    assert any("too few" in failure for failure in verdict["failures"])


def test_approved_score_rejects_an_estimate_that_stops_publishing():
    truth, estimate, zones = _synthetic_run()
    verdict = score_run(truth, estimate[:20], zones)
    assert verdict["pass"] is False
    assert any("stopped publishing" in failure for failure in verdict["failures"])


def test_approved_score_rejects_queued_estimates_with_regressing_timestamps():
    truth, estimate, zones = _synthetic_run()
    estimate[10], estimate[11] = estimate[11], estimate[10]
    verdict = score_run(truth, estimate, zones)
    assert verdict["pass"] is False
    assert any("timestamps were not strictly increasing" in failure for failure in verdict["failures"])


def test_approved_score_rejects_nonfinite_truth_instead_of_passing_nan_metrics():
    truth, estimate, zones = _synthetic_run()
    truth[12]["x"] = math.nan
    verdict = score_run(truth, estimate, zones)
    assert verdict["pass"] is False
    assert any("non-finite" in failure for failure in verdict["failures"])


def test_scored_mode_cannot_pass_when_the_run_itself_has_a_plumbing_failure():
    verdict = score_run(*_synthetic_run())
    combined = check_gnss.include_run_problems(verdict, ["fixed route did not complete"])
    assert combined["pass"] is False
    assert "fixed route did not complete" in combined["failures"]


def test_scored_mode_is_the_default_without_an_approval_flag(monkeypatch, tmp_path):
    truth, estimate, zones = _synthetic_run()
    monkeypatch.setattr(check_gnss, "run_route", lambda *_args, **_kwargs: ({"problems": []}, truth, estimate, zones))
    monkeypatch.setattr(check_gnss.sys, "argv", ["check_gnss.py", "--run-root", str(tmp_path / "run")])
    assert check_gnss.main() == 0


def test_both_filters_hold_lateral_velocity_at_zero():
    # A differential-drive robot cannot move sideways. Left unmeasured, the map
    # filter's lateral velocity ran away and carried the estimate off during dropouts.
    config = yaml.safe_load((SIM / "config/campus_localization.yaml").read_text())
    for name in ("ekf_odom", "ekf_map"):
        assert config[name]["ros__parameters"]["odom0_config"][7] is True, name


SHADOW = [{"name": "shadow", "polygon": [[10, -1], [15, -1], [15, 1], [10, 1]]}]


def test_gate_decides_a_fix_from_the_pose_at_its_own_stamp_not_the_latest_one():
    gate = DropoutGate(SHADOW, first_fix_s=0.0)
    gate.add_pose(1.0, 9.0, 0.0)
    assert gate.add_fix(1.5, "entering") == []          # no pose at or after the stamp yet
    assert gate.add_pose(2.0, 11.0, 0.0) == [("entering", "shadow")]     # (10.0, 0.0) at t=1.5
    gate.add_pose(3.0, 16.0, 0.0)
    assert gate.add_fix(2.1, "still inside") == [("still inside", "shadow")]
    assert gate.add_fix(3.0, "left") == [("left", None)]


def test_receiver_has_no_fix_during_its_first_seconds():
    # A fix delivered while navsat_transform is still starting is converted before
    # the datum applies and lands thousands of kilometres away.
    gate = DropoutGate(SHADOW)
    gate.add_pose(0.0, 0.0, 0.0)
    gate.add_pose(5.0, 0.0, 0.0)
    assert gate.add_fix(0.004, "first") == [("first", DropoutGate.NO_FIX_YET)]
    assert gate.add_fix(1.99, "early") == [("early", DropoutGate.NO_FIX_YET)]
    assert gate.add_fix(2.0, "acquired") == [("acquired", None)]


def test_gate_withholds_a_fix_older_than_every_known_pose():
    gate = DropoutGate(SHADOW, first_fix_s=0.0)
    assert gate.add_fix(0.5, "early") == []
    assert gate.add_pose(1.0, 0.0, 0.0) == [("early", DropoutGate.NO_POSE)]


def _timeline():
    # outside 0-9 s, inside 10-19 s, outside 20-29 s
    return [(float(t), 10 <= t < 20) for t in range(30)]


def test_gnss_arriving_all_the_time_outside_zones_is_not_an_outage():
    stamps = [t * 0.5 for t in range(0, 20)] + [t * 0.5 for t in range(40, 59)]
    assert gnss_outage_failures("/odometry/gps", stamps, _timeline()) == []


def test_gnss_that_stops_mid_route_is_an_outage():
    stamps = [t * 0.5 for t in range(0, 20)]            # nothing after the zone exit
    failures = gnss_outage_failures("/odometry/gps", stamps, _timeline())
    assert failures and "/odometry/gps" in failures[0]


def test_gnss_that_never_publishes_is_an_outage():
    assert gnss_outage_failures("/gnss/fix", [], _timeline())


def test_scoring_window_drops_the_stationary_time_before_and_after_the_drive():
    rows = [{"t": float(t), "x": 0.0, "y": 0.0} for t in range(100)]
    assert [row["t"] for row in route_window(rows, 40.0, 42.0)] == [40.0, 41.0, 42.0]
    assert [row["t"] for row in route_window(rows, 40.0, 42.0, margin_s=1.0)] == [39.0, 40.0, 41.0, 42.0, 43.0]


def test_one_good_sample_is_not_a_recovery():
    truth, estimate, zones = _synthetic_run()
    for row in estimate:
        if 16 <= row["t"] <= 29 and row["t"] != 17:
            row["y"] = 2.9
    verdict = score_run(truth, estimate, zones)
    assert any("recovery" in failure for failure in verdict["failures"])


def test_building_the_campus_robot_fails_loudly_if_the_shared_model_changes(monkeypatch, tmp_path):
    changed = tmp_path / "model.sdf"
    changed.write_text(campus.ROBOT_MODEL_FILE.read_text().replace("<pose>0 0 0.16 0 0 0</pose>", "<pose/>"))
    monkeypatch.setattr(campus, "ROBOT_MODEL_FILE", changed)
    with pytest.raises(ValueError, match="robot model"):
        campus.build_world()


def _alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_stopping_a_launch_also_kills_children_that_outlived_it(tmp_path):
    pid_file = tmp_path / "child"
    leader = subprocess.Popen(["bash", "-c", f"sleep 60 & echo $! > {pid_file}"], start_new_session=True)
    leader.wait(timeout=5)
    child = int(pid_file.read_text())
    assert _alive(child)
    try:
        check_gnss.stop_process_group(leader)
        deadline = time.monotonic() + 5
        while _alive(child) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _alive(child)
    finally:
        if _alive(child):
            os.kill(child, 9)
