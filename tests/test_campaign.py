"""Campaign runner (ticket 17). Seam S2: a declarative campaign (command, repeats, wall cap, mission spec) in, a table out.

The stack is replaced by small fake commands that write a run record the way the recorder does, so the tests are fast
and need no simulator. Expected values are literals worked out by hand.
"""
import json, os, subprocess, sys, textwrap, time
from pathlib import Path

import pytest

from patrol_campaign import audit, run_campaign, spread_report, summarise
from test_patrol_eval import SPEC, dwell, leg, patrol, write_record

FAKE_OK = textwrap.dedent("""
    import json, sys, time
    sys.path.insert(0, {tests!r})
    from test_patrol_eval import patrol, write_record
    run_dir, dy = sys.argv[1], 0.1 * float(sys.argv[2])
    path = [(x, y + dy, yaw) for (x, y, yaw) in patrol()]
    write_record(run_dir + "/run_record.jsonl", path)
""").format(tests=str(Path(__file__).parent))


@pytest.fixture
def mission(tmp_path):
    p = tmp_path / "mission.json"
    p.write_text(json.dumps(SPEC))
    return p


def campaign(tmp_path, mission, code, repeats=3, cap_s=10.0, args=("0.0",), **over):
    script = tmp_path / "fake_stack.py"
    script.write_text(code)
    spec = {"name": "fake", "mission": str(mission), "repeats": repeats, "cap_s": cap_s,
            "command": [sys.executable, str(script), "{run_dir}", *args]}
    spec.update(over)
    return spec


def test_every_planned_run_is_a_row_and_passing_runs_are_passed(tmp_path, mission):
    out = tmp_path / "out"
    table = run_campaign(campaign(tmp_path, mission, FAKE_OK), out)
    assert [r["index"] for r in table["runs"]] == [0, 1, 2]
    assert [r["status"] for r in table["runs"]] == ["passed"] * 3
    assert table["summary"]["planned"] == 3 and table["summary"]["passed"] == 3 and table["summary"]["pass_rate"] == 1.0
    assert audit(table, out) == []
    assert (out / "table.json").exists() and (out / "table.md").exists()


def test_a_hung_stack_is_aborted_at_the_cap_and_counted_failed(tmp_path, mission):
    hang = "import subprocess, sys, time\nsubprocess.Popen(['sleep', '300'])\ntime.sleep(300)\n"
    out = tmp_path / "out"
    t0 = time.time()
    table = run_campaign(campaign(tmp_path, mission, hang, repeats=1, cap_s=2.0), out)
    assert time.time() - t0 < 30
    row = table["runs"][0]
    assert row["status"] == "aborted" and row["capped"] is True
    assert 2.0 <= row["wall_s"] < 25.0
    assert table["summary"]["aborted"] == 1 and table["summary"]["passed"] == 0 and table["summary"]["pass_rate"] == 0.0
    assert audit(table, out) == []
    # the whole process group went down: no child sleeping 300 s is left behind from this run
    left = subprocess.run(["pgrep", "-f", "sleep 30[0]"], capture_output=True, text=True).stdout.split()
    assert left == []


def test_a_failed_start_is_kept_in_the_table(tmp_path, mission):
    out = tmp_path / "out"
    table = run_campaign(campaign(tmp_path, mission, "pass\n", repeats=2), out)    # exits 0, writes nothing
    assert [r["status"] for r in table["runs"]] == ["failed_start", "failed_start"]
    assert table["summary"]["failed_start"] == 2 and table["summary"]["pass_rate"] == 0.0
    assert audit(table, out) == []


def test_a_robot_that_never_moves_is_a_failed_start(tmp_path, mission):
    code = FAKE_OK.replace("patrol()", "[(0.0, 0.0, 0.0)] * 400")
    table = run_campaign(campaign(tmp_path, mission, code, repeats=1), tmp_path / "out")
    assert table["runs"][0]["status"] == "failed_start"


def test_exit_code_of_the_command_vetoes_a_passing_record(tmp_path, mission):
    code = FAKE_OK + "\nsys.exit(3)\n"
    table = run_campaign(campaign(tmp_path, mission, code, repeats=1), tmp_path / "out")
    row = table["runs"][0]
    assert row["status"] == "failed" and row["exit_code"] == 3 and "command_exit_3" in row["reasons"]


def test_a_failing_verdict_is_failed_with_the_evaluator_reasons(tmp_path, mission):
    code = FAKE_OK.replace("patrol()", "patrol(('B', 'A'))")        # wrong order
    row = run_campaign(campaign(tmp_path, mission, code, repeats=1), tmp_path / "out")["runs"][0]
    assert row["status"] == "failed" and "out_of_order" in row["reasons"]


def test_the_run_gets_its_own_folder_and_the_placeholders(tmp_path, mission):
    code = "import sys; open(sys.argv[1] + '/seen.txt', 'w').write(' '.join(sys.argv[2:]))\n"
    out = tmp_path / "out"
    table = run_campaign(campaign(tmp_path, mission, code, repeats=2, args=("{index}", "{seed}")), out)
    assert (out / "run-00" / "seen.txt").read_text() == "0 42"
    assert (out / "run-01" / "seen.txt").read_text() == "1 42"
    assert table["runs"][1]["run_dir"] == str(out / "run-01")


def test_existing_output_folder_is_never_overwritten(tmp_path, mission):
    out = tmp_path / "out"
    run_campaign(campaign(tmp_path, mission, FAKE_OK, repeats=1), out)
    with pytest.raises(FileExistsError):
        run_campaign(campaign(tmp_path, mission, FAKE_OK, repeats=1), out)


# --- statistics --------------------------------------------------------------------------------------------------

def rows(times, statuses=None):
    statuses = statuses or ["passed"] * len(times)
    return [{"index": i, "status": s, "mission_time": t, "mission_time_moving": t - 1.0 if t else None, "wall_s": 10.0,
             "collisions": 0, "path_length": 10.0 + i * 0.1, "min_clearance": 0.4} for i, (t, s) in enumerate(zip(times, statuses))]


def test_summary_median_worst_and_spread_over_passed_runs():
    s = summarise(rows([10.0, 12.0, 11.0, 15.0, 10.5]), planned=5)
    assert s["passed"] == 5 and s["mission_time"]["median"] == 11.0 and s["mission_time"]["worst"] == 15.0
    assert s["mission_time"]["spread"] == 5.0 and s["mission_time"]["min"] == 10.0
    assert s["mission_time_moving"]["median"] == 10.0


def test_failed_runs_are_in_the_counts_but_not_in_the_time_statistics():
    s = summarise(rows([10.0, None, 14.0], ["passed", "aborted", "passed"]), planned=3)
    assert s["passed"] == 2 and s["aborted"] == 1 and s["pass_rate"] == pytest.approx(2 / 3)
    assert s["mission_time"]["worst"] == 14.0 and s["mission_time"]["n"] == 2
    assert s["scenario_pass"] is False                                  # a stack passes only if every repeat passes


def test_summary_with_no_passed_run_has_no_times_and_does_not_crash():
    s = summarise(rows([None, None], ["aborted", "failed_start"]), planned=2)
    assert s["mission_time"] is None and s["pass_rate"] == 0.0


def test_summary_refuses_a_table_with_fewer_rows_than_planned():
    with pytest.raises(ValueError, match="2 rows for 3 planned"):
        summarise(rows([1.0, 2.0]), planned=3)


# --- audit: the table must match what is on disk -----------------------------------------------------------------

def test_audit_catches_a_dropped_run_a_dropped_failed_start_and_a_hung_run_marked_passed(tmp_path, mission):
    out = tmp_path / "out"
    table = run_campaign(campaign(tmp_path, mission, "pass\n", repeats=2), out)    # two failed starts
    dropped = json.loads(json.dumps(table)); dropped["runs"] = dropped["runs"][:1]
    assert any("run-01" in p for p in audit(dropped, out))                         # folder on disk, no row
    lied = json.loads(json.dumps(table)); lied["runs"][0]["status"] = "passed"
    assert any("run-00" in p and "passed" in p for p in audit(lied, out))          # claims pass, evaluator says no
    renum = json.loads(json.dumps(table)); renum["runs"][1]["index"] = 5
    assert audit(renum, out) != []                                                 # indices must be 0..n-1
    hang = "import time\ntime.sleep(300)\n"
    out2 = tmp_path / "out2"
    t2 = run_campaign(campaign(tmp_path, mission, hang, repeats=1, cap_s=1.5), out2)
    liar = json.loads(json.dumps(t2)); liar["runs"][0]["status"] = "failed"
    assert any("capped" in p for p in audit(liar, out2))                           # a capped run must say aborted


# --- spread report -----------------------------------------------------------------------------------------------

def test_spread_report_final_pose_and_path_deviation(tmp_path, mission):
    out = tmp_path / "out"
    # run k shifts the whole path sideways by 0.1 m * k: run-00 is the reference, run-01 is 0.1 m off, run-02 0.2 m
    spec = campaign(tmp_path, mission, FAKE_OK, repeats=3, args=("{index}",))
    table = run_campaign(spec, out)
    assert [r["status"] for r in table["runs"]] == ["passed"] * 3
    rep = spread_report(table, json.loads(mission.read_text()))
    assert rep["reference_run"] == 0
    assert rep["final_pose"]["max_pair_distance_m"] == pytest.approx(0.2, abs=1e-6)
    dev = {d["index"]: d for d in rep["path_deviation"]}
    assert dev[0]["max_m"] == 0.0
    assert dev[1]["max_m"] == pytest.approx(0.1, abs=0.01) and dev[2]["max_m"] == pytest.approx(0.2, abs=0.01)
    assert rep["mission_time"]["spread"] >= 0.0
    assert "Final pose" in rep["markdown"] and "P1" in rep["markdown"]


def test_rows_carry_idle_fraction_path_ratio_and_cpu_when_available(tmp_path, mission):
    code = FAKE_OK + "\nimport json\njson.dump({'planner_server': 1.5}, open(sys.argv[1] + '/cpu.json', 'w'))\n"
    table = run_campaign(campaign(tmp_path, mission, code, repeats=2), tmp_path / "out")
    r = table["runs"][0]
    assert 0.0 < r["idle_fraction"] < 0.5 and r["path_ratio"] == pytest.approx(1.0, rel=0.1) and r["cpu"] == {"planner_server": 1.5}
    assert table["summary"]["path_ratio"]["n"] == 2 and table["summary"]["idle_fraction"]["median"] > 0
