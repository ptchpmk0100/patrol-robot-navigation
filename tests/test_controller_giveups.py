"""Ticket 49 seam 1: count the controller give-ups in a check-mapping folder (no simulation; a synthetic folder with known numbers)."""

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_controller_giveups", Path(__file__).resolve().parents[1] / "tools" / "check_controller_giveups.py")
giveups = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(giveups)

WARN = "[controller_server-10] [WARN] [{t}] [controller_server]: RegulatedPurePursuitController detected collision ahead!\n"
ERR = "[controller_server-10] [ERROR] [{t}] [controller_server]: Controller patience exceeded\n"
OTHER = "[controller_server-10] [INFO] [{t}] [controller_server]: Received a goal, begin computing control effort.\n"


def make_folder(tmp_path):
    """rep0 is clean; rep1 has 3 collision-ahead warnings and 1 give-up, first warning at unix time 1000.4, and misses room 7."""
    for rep, text in (("rep0", OTHER.format(t="999.100")),
                      ("rep1", OTHER.format(t="1000.100") + WARN.format(t="1000.400") + WARN.format(t="1000.450")
                       + WARN.format(t="1000.500") + ERR.format(t="1000.500"))):
        run = tmp_path / rep / "gen_s2"
        run.mkdir(parents=True)
        (run / "launch.log").write_text(text)
    run1 = tmp_path / "rep1" / "gen_s2"
    rows = [{"type": "header", "wall_start": 1000.0}] + [
        {"type": "pose", "t": w, "wall": w, "poses": {"patrol_bot": [x, 2.0, 0.1, 0.0, 0.0, 0.0, 1.0]}} for w, x in ((0.2, 0.0), (0.4, 1.0), (0.8, 5.0))]
    (run1 / "run_record.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    (run1 / "world.sdf").write_text(
        '<sdf><world><model name="ground"><pose>0 0 0 0 0 0</pose><link><collision><geometry><plane><size>80 80</size></plane></geometry></collision></link></model>'
        '<model name="wall_n"><static>true</static><pose>1 2.9 1.0 0 0 0</pose><link><collision name="c"><geometry><box><size>4.0 0.2 2.0</size></box></geometry></collision></link></model>'
        '</world></sdf>')
    summary = {"runs": {"2.0": {"seed": 2, "repeat": 0, "missed_waypoints": []},
                        "2.1": {"seed": 2, "repeat": 1, "missed_waypoints": [7]}}}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    return tmp_path


def test_counts_giveups_and_warnings_per_run(tmp_path):
    rows = giveups.report(make_folder(tmp_path))
    assert [(r["repeat"], r["giveups"], r["collision_ahead"]) for r in rows] == [(0, 0, 0), (1, 1, 3)]


def test_exit_status_is_1_when_a_run_has_a_giveup(tmp_path):
    assert giveups.main([str(make_folder(tmp_path))]) == 1


def test_exit_status_is_0_when_no_run_has_a_giveup(tmp_path):
    folder = make_folder(tmp_path)
    (folder / "rep1" / "gen_s2" / "launch.log").write_text(OTHER.format(t="1000.1"))
    assert giveups.main([str(folder)]) == 0


def test_first_warning_is_placed_at_the_true_robot_pose_with_the_gap_to_the_nearest_obstacle(tmp_path):
    row = giveups.report(make_folder(tmp_path))[1]
    assert row["first_event_xy"] == [1.0, 2.0]
    assert row["first_event_gap_m"] == pytest.approx(0.41)   # body 1.0 x 0.78 at (1, 2): top edge y 2.39; wall underside y 2.8


def test_a_run_without_warnings_has_no_first_event(tmp_path):
    row = giveups.report(make_folder(tmp_path))[0]
    assert row["first_event_xy"] is None and row["first_event_gap_m"] is None


def test_missed_rooms_come_from_the_summary(tmp_path):
    rows = giveups.report(make_folder(tmp_path))
    assert [r["missed_rooms"] for r in rows] == [[], [7]]


def add_post(folder, y):
    """A 0.2 x 0.2 post at (1, y) in the rep1 world, next to the robot at (1, 2)."""
    sdf = folder / "rep1" / "gen_s2" / "world.sdf"
    post = f'<model name="post"><pose>1 {y} 1.0 0 0 0</pose><link><collision name="c"><geometry><box><size>0.2 0.2 2.0</size></box></geometry></collision></link></model>'
    sdf.write_text(sdf.read_text().replace("</world>", post + "</world>"))


def test_a_turn_in_place_is_free_when_every_obstacle_is_further_than_the_body_radius(tmp_path):
    # wall underside is 0.8 m from the centre (1, 2); the body corner reaches 0.634 m (sqrt(0.5^2 + 0.39^2))
    assert giveups.report(make_folder(tmp_path))[1]["first_event_spin_blocked"] == 0.0


def test_a_turn_in_place_is_blocked_at_some_headings_when_an_obstacle_is_inside_the_body_radius(tmp_path):
    folder = make_folder(tmp_path)
    add_post(folder, 2.6)   # post underside 0.5 m from the centre: the long sides (0.39 m) clear it, the ends (0.5 m) just touch it
    blocked = giveups.report(folder)[1]["first_event_spin_blocked"]
    assert 0.0 < blocked < 1.0


def test_driving_straight_ahead_for_0_6_m_is_free_when_nothing_is_in_the_way(tmp_path):
    assert giveups.report(make_folder(tmp_path))[1]["first_event_ahead_gap_m"] == pytest.approx(0.41)


def test_driving_straight_ahead_reports_a_touch_when_an_obstacle_stands_in_the_way(tmp_path):
    folder = make_folder(tmp_path)
    sdf = folder / "rep1" / "gen_s2" / "world.sdf"
    box = '<model name="box"><pose>2.0 2.0 1.0 0 0 0</pose><link><collision name="c"><geometry><box><size>0.2 0.2 2.0</size></box></geometry></collision></link></model>'
    sdf.write_text(sdf.read_text().replace("</world>", box + "</world>"))
    # body front edge is at x 1.5 now, box left edge at 1.9; after 0.6 m the front edge is at 2.1: inside the box
    assert giveups.report(folder)[1]["first_event_ahead_gap_m"] == 0.0
