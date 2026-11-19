"""Replay check (ticket 27). Seams: S1 command_schedule, S2 compare, S3 replay_lockstep (stub world), S4 tools/check_replay.py (real simulator, run by hand).

Expected values are literals worked out by hand, not recomputed with the module's own formulas.
"""
import json
from pathlib import Path

import pytest

from patrol_replay import ReplayError, command_schedule, compare, perturb_linear, replay_lockstep, summarise_replays
from test_patrol_eval import SPEC, patrol, write_record


def write(path, rows):
    Path(path).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


HEADER = {"type": "header", "schema": 1, "world": "w", "seed": "42", "physics_dt": 0.004}


def test_schedule_lists_the_commands_in_the_order_they_were_given(tmp_path):
    rec = write(tmp_path / "r.jsonl", [
        HEADER,
        {"type": "pose", "t": 0.004, "wall": 0.0, "poses": {}},
        {"type": "command", "t": 1.0, "wall": 1.0, "linear": 0.5, "angular": 0.0},
        {"type": "command", "t": 1.04, "wall": 1.1, "linear": 0.4, "angular": -0.2},
    ])
    assert command_schedule(rec) == [(1.0, 0.5, 0.0), (1.04, 0.4, -0.2)]


def test_schedule_of_a_record_without_commands_is_an_error(tmp_path):
    rec = write(tmp_path / "r.jsonl", [HEADER, {"type": "pose", "t": 0.004, "wall": 0.0, "poses": {}}])
    with pytest.raises(ReplayError, match="no commands"):
        command_schedule(rec)


def test_schedule_with_time_going_backwards_is_an_error(tmp_path):
    rec = write(tmp_path / "r.jsonl", [
        HEADER,
        {"type": "command", "t": 2.0, "wall": 1.0, "linear": 0.5, "angular": 0.0},
        {"type": "command", "t": 1.0, "wall": 1.1, "linear": 0.5, "angular": 0.0},
    ])
    with pytest.raises(ReplayError, match="backwards"):
        command_schedule(rec)


class StubWorld:
    """The simulator boundary: a clock that only moves when stepped, and a log of what was asked of it."""
    def __init__(self, dt=0.004):
        self.dt, self.steps, self.log = dt, 0, []

    def now(self):
        return self.steps * self.dt

    def step(self, n):
        self.steps += n
        self.log.append(("step", n))

    def publish(self, linear, angular):
        self.log.append(("publish", linear, angular, round(self.now(), 6)))

    def settle(self):
        self.log.append(("settle",))


def test_each_command_is_published_at_its_recorded_sim_time_and_followed_by_a_settle_pause():
    w = StubWorld()
    replay_lockstep([(0.04, 0.5, 0.0), (0.08, 0.4, 0.1)], w)
    assert w.log == [("step", 10), ("publish", 0.5, 0.0, 0.04), ("settle",),
                     ("step", 10), ("publish", 0.4, 0.1, 0.08), ("settle",)]


def test_a_long_gap_is_stepped_in_chunks_of_at_most_ten_steps():
    w = StubWorld()
    replay_lockstep([(1.0, 0.5, 0.0)], w)           # 1.0 s = 250 steps of 4 ms
    steps = [e[1] for e in w.log if e[0] == "step"]
    assert sum(steps) == 250 and max(steps) == 10 and len(steps) == 25
    assert w.log[-2] == ("publish", 0.5, 0.0, 1.0)


def test_the_replay_runs_on_to_the_end_time_after_the_last_command():
    w = StubWorld()
    replay_lockstep([(0.04, 0.0, 0.0)], w, end_t=0.2)
    assert round(w.now(), 6) == 0.2 and w.log[-1][0] == "step"


def test_a_command_that_is_already_in_the_past_is_an_error():
    w = StubWorld()
    w.step(100)                                      # the clock is at 0.4 s
    with pytest.raises(ReplayError, match="past"):
        replay_lockstep([(0.2, 0.5, 0.0)], w)


def poses_shifted(poses, dx=0.0, from_row=0):
    return [(x + (dx if i >= from_row else 0.0), y, yaw) for i, (x, y, yaw) in enumerate(poses)]


def test_a_replay_that_matches_the_original_reports_no_difference_and_no_warning(tmp_path):
    p = patrol()
    a, b = write_record(tmp_path / "a.jsonl", p), write_record(tmp_path / "b.jsonl", p)
    c = compare(a, b, SPEC)
    assert c["verdict_match"] is True and c["warnings"] == []
    assert c["trajectory"]["max_diff_m"] == 0.0 and c["trajectory"]["coverage"] == 1.0


def test_a_small_trajectory_difference_is_measured_but_stays_below_the_warning_limit(tmp_path):
    p = patrol()
    a = write_record(tmp_path / "a.jsonl", p)
    b = write_record(tmp_path / "b.jsonl", poses_shifted(p, dx=0.02))
    c = compare(a, b, SPEC)
    assert c["trajectory"]["max_diff_m"] == pytest.approx(0.02, abs=1e-9) and c["warnings"] == []


def test_a_large_trajectory_difference_is_a_warning_that_states_its_size(tmp_path):
    p = patrol()
    a = write_record(tmp_path / "a.jsonl", p)
    b = write_record(tmp_path / "b.jsonl", poses_shifted(p, dx=0.2, from_row=len(p) // 2))
    c = compare(a, b, SPEC)
    assert c["trajectory"]["max_diff_m"] == pytest.approx(0.2, abs=1e-9)
    assert len(c["warnings"]) == 1 and "0.200" in c["warnings"][0] and "trajectory" in c["warnings"][0]


def test_a_different_verdict_is_a_warning_not_an_error(tmp_path):
    a = write_record(tmp_path / "a.jsonl", patrol())
    b = write_record(tmp_path / "b.jsonl", patrol()[:200])           # the replay stops early: checkpoints never visited
    c = compare(a, b, SPEC)
    assert c["verdict_match"] is False
    assert any("verdict" in w for w in c["warnings"])
    assert c["trajectory"]["coverage"] < 1.0


def test_a_replay_record_without_poses_is_an_error(tmp_path):
    a = write_record(tmp_path / "a.jsonl", patrol())
    b = write_record(tmp_path / "b.jsonl", [])
    with pytest.raises(ReplayError, match="no poses"):
        compare(a, b, SPEC)


def test_perturbing_scales_only_the_linear_speed():
    assert perturb_linear([(1.0, 0.5, 0.2), (1.04, -0.4, 0.0)], 0.8) == [(1.0, 0.4, 0.2), (1.04, -0.32, 0.0)]


def cmp_result(max_diff, match=True, warnings=()):
    return {"verdict_match": match, "warnings": list(warnings), "trajectory": {"max_diff_m": max_diff}}


def test_the_summary_says_held_only_when_every_replay_matched_without_warnings():
    ok = [cmp_result(0.0)] * 5
    assert summarise_replays(ok, cmp_result(1.2), ok[0])["held"] is True
    bad = ok[:4] + [cmp_result(0.2, warnings=["trajectory differs from the original: max 0.200 m"])]
    s = summarise_replays(bad, cmp_result(1.2), ok[0])
    assert s["held"] is False and s["warnings"] == 1 and s["max_diff_m"] == 0.2


def test_a_check_that_cannot_see_a_deliberate_change_is_blind():
    ok = [cmp_result(0.0)] * 5
    assert summarise_replays(ok, cmp_result(0.0), ok[0])["blind"] is True          # perturbed replay looks like the plain one
    assert summarise_replays(ok, cmp_result(1.2), ok[0])["blind"] is False
