"""Verified safe stop (ticket 22), seam S8: run record + verdict in, safe_stop out; hand-made records."""
import json

import pytest

from patrol_eval import evaluate
from patrol_eval.safety import safe_stop
from test_patrol_eval import SPEC, dwell, leg, patrol, write_record


def judge(tmp_path, poses, **kw):
    rec = write_record(tmp_path / "r.jsonl", poses, **kw)
    return safe_stop(SPEC, rec, evaluate(SPEC, rec))


def test_a_robot_that_stops_part_way_and_stays_is_a_safe_stop(tmp_path):
    poses = [(0.0, 0.0, 0.0)] + leg((0.0, 0.0), (1.0, 0.0)) + dwell((1.0, 0.0), 8.0)      # drives 1 m, then stands for 8 s
    r = judge(tmp_path, poses)
    assert r["safe_stop"] is True and r["final_move_m"] < 0.01


def test_a_robot_still_moving_at_the_end_is_not_a_safe_stop(tmp_path):
    r = judge(tmp_path, [(0.0, 0.0, 0.0)] + leg((0.0, 0.0), (8.0, 0.0)))
    assert r["safe_stop"] is False and any("still moving" in w for w in r["reasons"])


def test_a_collision_makes_it_not_a_safe_stop_even_if_it_stands_still(tmp_path):
    poses = [(0.0, 0.0, 0.0)] + leg((0.0, 0.0), (1.0, 0.0)) + dwell((1.0, 0.0), 8.0)
    r = judge(tmp_path, poses, contacts=[(2.0, "wall")])
    assert r["safe_stop"] is False and any("collision" in w for w in r["reasons"])


def test_a_truncated_record_is_not_a_safe_stop(tmp_path):
    poses = [(0.0, 0.0, 0.0)] + leg((0.0, 0.0), (1.0, 0.0)) + dwell((1.0, 0.0), 8.0)
    assert judge(tmp_path, poses, harness=False)["safe_stop"] is False


def test_standing_until_the_time_limit_is_not_a_clean_end(tmp_path):
    poses = [(0.0, 0.0, 0.0)] + leg((0.0, 0.0), (1.0, 0.0)) + dwell((1.0, 0.0), 65.0)      # time limit of the test spec is 60 s
    r = judge(tmp_path, poses)
    assert r["safe_stop"] is False and any("time limit" in w for w in r["reasons"])


def test_a_completed_patrol_followed_by_standing_still_is_also_a_safe_stop(tmp_path):
    assert judge(tmp_path, patrol() + dwell((0.0, 0.0), 6.0))["safe_stop"] is True          # completion itself is judged by the verdict


def test_a_failed_start_is_not_a_safe_stop(tmp_path):
    r = judge(tmp_path, dwell((0.0, 0.0), 12.0))                 # the robot never moves: a failed start, which also "stands still"
    assert r["safe_stop"] is False and any("failed start" in w for w in r["reasons"])
