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
