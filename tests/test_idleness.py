"""Ticket 35: idleness per checkpoint, worked out by hand."""
import pytest

from patrol_eval.idleness import idleness, summary


def test_visited_checkpoints_get_first_and_final_idleness_and_the_larger_is_the_worst():
    r = idleness(["A", "B"], {"A": 30.0, "B": 90.0}, 10.0, 110.0)         # run 100 s long
    assert r["A"] == {"first_s": 20.0, "final_s": 80.0, "worst_s": 80.0}
    assert r["B"] == {"first_s": 80.0, "final_s": 20.0, "worst_s": 80.0}


def test_an_unvisited_checkpoint_is_idle_for_the_whole_run():
    r = idleness(["A", "B"], {"A": 5.0}, 0.0, 50.0)
    assert r["B"] == {"first_s": None, "final_s": 50.0, "worst_s": 50.0}


def test_summary_and_an_empty_patrol():
    r = idleness(["A", "B"], {"A": 10.0, "B": 20.0}, 0.0, 40.0)
    assert summary(r) == {"mean_worst_s": pytest.approx(25.0), "max_worst_s": 30.0}
    assert summary({}) == {"mean_worst_s": None, "max_worst_s": None}


def test_the_verdict_carries_idleness_per_checkpoint(tmp_path):
    import json
    from patrol_eval import evaluate
    spec = {"schema": 1, "world": "explicit", "seed": 1, "start_pose": [0, 0, 0], "robot": {"name": "patrol_bot", "half_length": 0.5, "half_width": 0.3},
            "checkpoints": [{"id": "A", "position": [2.0, 0.0], "radius": 0.5, "inspect_s": 1.0, "optional": False}],
            "dock": {"position": [0.0, 0.0], "radius": 0.5}, "obstacles": [], "fault_script": None, "stack": "baseline", "time_limit_s": 60.0}
    rows = [{"type": "header"}]
    for i in range(0, 1501):                       # 30 s: out to x = 2 m by 4 s, wait until 7 s, back to the dock
        t = i * 0.02
        x = min(2.0, t * 0.5) if t < 4 else (2.0 if t < 7 else max(0.0, 2.0 - (t - 7) * 0.5))
        rows.append({"type": "pose", "t": round(t, 3), "poses": {"patrol_bot": [x, 0, 0.1, 0, 0, 0, 1]}})
    rows.append({"type": "harness", "aborted": False})
    p = tmp_path / "rec.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    v = evaluate(spec, p)
    # inside the 0.5 m radius from x = 1.5 (t = 3 s); the inspect time of 1 s completes at t = 4 s; the record ends at 30 s
    assert v["idleness"]["A"] == {"first_s": pytest.approx(4.0), "final_s": pytest.approx(26.0), "worst_s": pytest.approx(26.0)}
