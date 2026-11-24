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
