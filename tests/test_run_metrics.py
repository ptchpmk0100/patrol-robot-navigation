"""Run metrics (ticket 21): idle fraction and path ratio, by hand from straight-line geometry."""
import json
from pathlib import Path

import pytest

from patrol_eval import metrics
from test_patrol_eval import SPEC, dwell, leg, patrol, write_record


def test_idle_fraction_counts_the_inspection_stops(tmp_path):
    rec = write_record(tmp_path / "r.jsonl", patrol())           # two 1 s inspections inside an 8.3 s moving mission
    f = metrics.idle_fraction(rec, SPEC)
    assert 0.2 < f < 0.3                                         # about 2 s of standing in about 8.3 s


def test_idle_fraction_is_zero_for_a_robot_that_never_stops(tmp_path):
    path = [(0.0, 0.0, 0.0)] + leg((0.0, 0.0), (2.0, 0.0)) + leg((2.0, 0.0), (2.0, 2.0)) + leg((2.0, 2.0), (0.0, 0.0))
    assert metrics.idle_fraction(write_record(tmp_path / "r.jsonl", path), SPEC) < 0.05


def test_idle_fraction_leaves_out_the_hold_before_the_first_motion(tmp_path):
    a = metrics.idle_fraction(write_record(tmp_path / "a.jsonl", patrol()), SPEC)
    b = metrics.idle_fraction(write_record(tmp_path / "b.jsonl", dwell((0.0, 0.0), 10.0) + patrol()), SPEC)
    assert b == pytest.approx(a, abs=0.02)


def test_reference_path_in_an_empty_room_is_the_straight_route():
    spec = json.loads(json.dumps(SPEC))
    # dock (0,0) -> A (2,0) -> B (2,2) -> dock: 2 + 2 + 2.83 = 6.83 m; 8-connected grid paths are within a few percent
    assert metrics.reference_path_length(spec) == pytest.approx(6.83, rel=0.03)


def test_path_ratio_of_a_detour():
    assert metrics.path_ratio(6.83 * 1.5, SPEC) == pytest.approx(1.5, rel=0.04)


def test_reference_path_goes_around_a_wall():
    spec = json.loads(json.dumps(SPEC))
    spec["obstacles"] = [{"name": "w", "pose": [1.0, 0.0, 0.0], "size": [0.2, 3.0]}]        # a wall between the dock and A
    straight = 6.83
    assert metrics.reference_path_length(spec) > straight + 1.0


def test_unreachable_checkpoint_gives_no_reference():
    spec = json.loads(json.dumps(SPEC))
    spec["obstacles"] = [{"name": "ring", "pose": [2.0, 0.0, 0.0], "size": [1.4, 1.4]}]     # a block sitting on checkpoint A
    assert metrics.reference_path_length(spec) is None
