"""Ticket 32: head-to-head comparison and config-swap audit (pure functions, no simulator)."""
import pytest

from patrol_h2h.compare import compare, config_swap_problems, voronoi_patrol_failures


def world(seed, passed=5, failed=0, fstart=0, aborted=0, t=100.0, clr=0.2, pr=1.0, coll=0):
    return {"seed": seed, "passed": passed, "failed": failed, "failed_start": fstart, "aborted": aborted, "mission_time_moving_median": t,
            "min_clearance_worst": clr, "path_ratio_median": pr, "collisions_total": coll}


def table(*worlds):
    return {"worlds": list(worlds)}


def test_ratio_regression_and_harness_attribution():
    base = table(world(1, t=100), world(2, t=100), world(3, passed=4, failed=1, t=100))
    own = table(world(1, t=110), world(2, passed=4, fstart=1, t=100), world(3, passed=5, t=130))
    c = compare(base, own)
    rows = {r["seed"]: r for r in c["worlds"]}
    assert rows[1]["time_ratio"] == pytest.approx(1.10) and rows[1]["within_limit"] and not rows[1]["regression"]
    assert rows[2]["regression"] and rows[2]["regression_harness_only"]           # failed start only
    assert not rows[3]["regression"] and not rows[3]["within_limit"]               # baseline not all-pass, ratio 1.3 above the limit
    t = c["total"]
    assert t["regressions"] == 1 and t["regressions_harness_only"] == 1 and t["worlds_over_limit"] == 1
    assert t["time_ratio_median"] == pytest.approx(1.10) and t["time_ratio_worst"] == pytest.approx(1.30)


def test_a_real_failure_is_a_regression_that_is_not_harness_only():
    c = compare(table(world(1)), table(world(1, passed=3, failed=2)))
    assert c["worlds"][0]["regression"] and not c["worlds"][0]["regression_harness_only"]


def test_different_world_sets_are_reported():
    c = compare(table(world(1), world(2)), table(world(1), world(3)))
    assert "different worlds" in c["problems"][0]


BASE = {"planner_server": {"ros__parameters": {"GridBased": {"plugin": "nav2_smac_planner::SmacPlanner2D"}}}}


def test_only_the_planner_plugin_entry_may_change():
    ok = {"planner_server": {"ros__parameters": {"GridBased": {"plugin": "pkg::Own", "w": 1.0}}}}
    assert config_swap_problems(BASE, ok, {"pkg::Own"}) == []
    assert "changes 'controller_server'" in config_swap_problems(BASE, {**ok, "controller_server": {}}, {"pkg::Own"})[0]
    other = {"planner_server": {"ros__parameters": {"GridBased": {"plugin": "pkg::Own"}, "expected_planner_frequency": 1.0}}}
    assert "only the planner plugin entry may differ" in config_swap_problems(BASE, other, {"pkg::Own"})[0]
    assert "baseline plugin" in config_swap_problems(BASE, {"planner_server": {"ros__parameters": {"GridBased": {"plugin": "nav2_smac_planner::SmacPlanner2D"}}}}, set())[0]
    assert "not registered" in config_swap_problems(BASE, ok, {"pkg::Else"})[0]
    assert "empty" in config_swap_problems(BASE, {}, set())[0]


def test_voronoi_patrol_passes_with_the_baselines_worst_clearance_and_within_the_time_limit():
    base = table(world(1, t=100, clr=0.2), world(2, passed=4, failed=1, t=100, clr=0.1))
    own = table(world(1, t=120, clr=0.1), world(2, passed=4, failed=1, t=100, clr=0.15))     # 0.1 is the baseline's worst; 1.2 is the limit
    assert voronoi_patrol_failures(compare(base, own)) == []


@pytest.mark.parametrize("own_world, word", [(world(1, clr=0.09), "clearance"), (world(1, t=121, clr=0.2), "time limit"),
                                             (world(1, passed=4, failed=1, clr=0.2), "complete"), (world(1, coll=1, clr=0.2), "collision")])
def test_voronoi_patrol_fails_on_less_clearance_slower_missions_incomplete_patrols_or_collisions(own_world, word):
    failures = voronoi_patrol_failures(compare(table(world(1, t=100, clr=0.1)), table(own_world)))
    assert len(failures) == 1 and word in failures[0]


def test_voronoi_patrol_does_not_blame_the_patrol_for_a_failed_start():
    assert voronoi_patrol_failures(compare(table(world(1)), table(world(1, passed=4, fstart=1)))) == []
