"""Ticket 28: the bake-off harness. Seam: a recording folder in, a measured and scored result out. Values are worked out from the geometry."""
import importlib.util, json, math, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

from patrol_bakeoff import harness, rule as rulemod
from patrol_bakeoff.geometry import T_BASE_LIDAR, mat_to_quat, mat_to_tum_row, pose_to_mat, read_tum
from patrol_bakeoff.recording import read_imu, read_meta, read_scans
from patrol_bakeoff.score import place_in_world, score_trajectory

ROOT = Path(__file__).resolve().parent.parent
EVO = Path.home() / ".local/share/patrol-evo-venv/bin"


def _logger():
    spec = importlib.util.spec_from_file_location("sensor_logger", ROOT / "ros2_ws/src/patrol_sim/scripts/sensor_logger.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_recording(folder, scans, imu=()):
    """Write a recording the way sensor_logger does: scans [(t_ns, xyz)], imu [(t_ns, accel, gyro)]."""
    lg = _logger()
    folder.mkdir(parents=True)
    with open(folder / "points.bin", "wb") as f:
        for t, xyz in scans:
            f.write(lg.encode_scan(t, xyz))
    with open(folder / "imu.bin", "wb") as f:
        for t, a, g in imu:
            f.write(lg.encode_imu(t, a, g))
    ts = [t for t, _ in scans]
    (folder / "meta.json").write_text(json.dumps({"scans": len(scans), "imu": len(imu), "first_t_ns": min(ts), "last_t_ns": max(ts)}))


def test_recording_roundtrip_drops_points_without_a_return(tmp_path):
    xyz = np.array([[1.0, 2.0, 3.0], [np.nan, 0, 0], [np.inf, 1, 1], [-4.0, 5.0, 6.0]])
    write_recording(tmp_path / "r", [(1_000_000_000, xyz), (2_000_000_000, xyz[:1])],
                    [(1_500_000_000, (0.0, 0.0, 9.81), (0.1, 0.2, 0.3))])
    scans = list(read_scans(tmp_path / "r"))
    assert [t for t, _ in scans] == [1_000_000_000, 2_000_000_000]
    assert scans[0][1].tolist() == [[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0]]
    t, v = read_imu(tmp_path / "r")
    assert t.tolist() == [1_500_000_000] and v[0].tolist() == [0.0, 0.0, 9.81, 0.1, 0.2, 0.3]
    assert read_meta(tmp_path / "r")["scans"] == 2


def test_truncated_recording_is_an_error_not_a_short_run(tmp_path):
    write_recording(tmp_path / "r", [(1, np.ones((10, 3)))])
    p = tmp_path / "r" / "points.bin"
    p.write_bytes(p.read_bytes()[:-5])
    with pytest.raises(ValueError):
        list(read_scans(tmp_path / "r"))


def test_quaternion_round_trip_for_a_quarter_turn():
    T = pose_to_mat(0, 0, 0, 0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4))      # +90 degrees about z
    assert np.allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(mat_to_quat(T[:3, :3]), (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)))


def test_placing_by_the_first_pose_turns_a_relative_lidar_path_into_the_world_base_path():
    # robot starts at (5, 2) facing +y (yaw 90 degrees), the lidar then moves 1 m forward in its own frame: the base ends at (5, 3)
    s = math.sin(math.pi / 4)
    start = pose_to_mat(5, 2, 0.15, 0, 0, s, s)
    truth = [(0.0, start), (1.0, start)]
    ahead = np.eye(4)
    ahead[0, 3] = 1.0
    placed = place_in_world([(0.0, np.eye(4)), (1.0, ahead)], truth)
    assert np.allclose(placed[0][1], start @ T_BASE_LIDAR @ np.linalg.inv(T_BASE_LIDAR))
    assert np.allclose(placed[1][1][:3, 3], [5.0, 3.0, 0.15])


def _record(path, poses):
    with open(path, "w") as f:
        f.write(json.dumps({"type": "header"}) + "\n")
        for t, (x, y, z) in poses:
            f.write(json.dumps({"type": "pose", "t": t, "poses": {"patrol_bot": [x, y, z, 0, 0, 0, 1]}}, separators=(",", ":")) + "\n")


@pytest.mark.skipif(not (EVO / "evo_ape").exists(), reason="evo not installed")
def test_ate_is_zero_for_the_true_path_and_the_size_of_a_constant_drift_otherwise(tmp_path):
    truth = [(round(0.02 * i, 3), (0.01 * i, 0.0, 0.15)) for i in range(0, 501)]       # 5 m straight, 10 s
    _record(tmp_path / "rec.jsonl", truth)
    meta = {"first_t_ns": 0, "last_t_ns": 10_000_000_000}
    for name, drift, expect in (("exact", 0.0, 0.0), ("drift", 0.1, 0.1)):
        # the candidate's lidar path relative to its start; a constant extra 0.1 m sideways offset after the first pose is a 0.1 m ATE
        rows = [mat_to_tum_row(t, pose_to_mat(x + (drift if t > 0 else 0.0), 0.0, 0.0, 0, 0, 0, 1)) for t, (x, _, _) in truth[::5]]
        (tmp_path / f"{name}.tum").write_text("".join(rows))
        r = score_trajectory(tmp_path / f"{name}.tum", tmp_path / "rec.jsonl", "patrol_bot", meta, tmp_path / name, EVO)
        assert r["ate_rmse"] == pytest.approx(expect, abs=2e-3)
        assert r["coverage"] == pytest.approx(1.0, abs=0.02)


def test_run_measured_reports_exit_code_wall_and_cpu(tmp_path):
    busy = [sys.executable, "-c", "import time\nt=time.process_time()\nwhile time.process_time()-t<0.5: pass"]
    r = harness.run_measured(busy)
    assert r["exit"] == 0 and r["cpu_s"] >= 0.45 and r["wall_s"] >= 0.45
    assert harness.run_measured([sys.executable, "-c", "raise SystemExit(3)"])["exit"] == 3


def test_a_stuck_candidate_is_killed_at_the_cap():
    r = harness.run_measured([sys.executable, "-c", "import time; time.sleep(30)"], cap_s=0.5)
    assert r["timed_out"] and r["wall_s"] < 5


def test_kiss_icp_candidate_follows_a_robot_driving_through_a_room(tmp_path):
    """The candidate contract end to end on synthetic data: scans of a 12 x 8 x 3 m room seen by a lidar that moves 0.1 m per scan along x."""
    rng = np.random.default_rng(0)
    pts = []
    for _ in range(4000):                          # random points on the six faces
        face = rng.integers(0, 6)
        p = rng.uniform([-6, -4, -1.5], [6, 4, 1.5])
        axis, sign = face // 2, (-1, 1)[face % 2]
        p[axis] = sign * (6, 4, 1.5)[axis]
        pts.append(p)
    room = np.array(pts) + rng.normal(0, 0.003, (4000, 3))
    scans = [(int(1e9 + 1e8 * k), (room - np.array([0.1 * k, 0, 0])).astype(np.float32)) for k in range(40)]
    write_recording(tmp_path / "rec", scans)
    out = tmp_path / "t.tum"
    r = subprocess.run([sys.executable, "-P", "-m", "patrol_bakeoff.run_candidate", "kiss-icp", "--recording", str(tmp_path / "rec"), "--out", str(out)],
                       env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin"}, capture_output=True, text=True)
    if "No module named" in r.stderr:
        pytest.skip("kiss-icp is not installed in this interpreter (uv sync)")
    assert r.returncode == 0, r.stderr
    traj = read_tum(out)
    assert len(traj) == 40
    assert traj[-1][1][0, 3] == pytest.approx(3.9, abs=0.15)
    assert abs(traj[-1][1][1, 3]) < 0.1


RULE = {"seeds": [1, 2], "real_time": {"min_real_time_factor": 2.0, "max_cpu_cores": 2.0}, "tie": {"margin_m": 0.01}}


def res(ate, rtf=5.0, cpu=1.0, cov=1.0):
    return {"ate_rmse": ate, "real_time_factor": rtf, "cpu_cores": cpu, "coverage": cov}


def test_decide_picks_the_lowest_mean_error_among_real_time_candidates():
    d = rulemod.decide({"a": {1: res(0.30), 2: res(0.20)}, "b": {1: res(0.10), 2: res(0.20)}, "slow": {1: res(0.01), 2: res(0.01, rtf=1.5)}}, RULE)
    assert d["winner"] == "b" and d["eligible"] == ["b", "a"]
    assert "real-time factor 1.50" in d["disqualified"]["slow"]


def test_decide_disqualifies_missing_seed_short_trajectory_and_cpu_hog():
    d = rulemod.decide({"nomiss": {1: res(0.1)}, "short": {1: res(0.1), 2: res(0.1, cov=0.5)}, "hog": {1: res(0.1, cpu=3.0), 2: res(0.1)},
                        "gap": {1: res(0.1), 2: {"ate_rmse": None, "real_time_factor": 9, "cpu_cores": 1}}}, RULE)
    assert d["winner"] is None and set(d["disqualified"]) == {"nomiss", "short", "hog", "gap"}


def test_decide_breaks_a_tie_within_the_margin_by_cpu():
    d = rulemod.decide({"a": {1: res(0.100, cpu=1.5), 2: res(0.100, cpu=1.5)}, "b": {1: res(0.105, cpu=0.5), 2: res(0.105, cpu=0.5)}}, RULE)
    assert d["winner"] == "b"


def _git(root, *a):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)


def test_the_rule_file_must_be_committed_and_older_than_every_result(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "acceptance").mkdir()
    rule = tmp_path / "acceptance/bakeoff_rule.json"
    rule.write_text("{}")
    assert rulemod.verify_rule_committed(tmp_path, tmp_path / "outputs/bakeoff") == [f"{rulemod.RULE_PATH} is not committed"]
    _git(tmp_path, "add", "."); _git(tmp_path, "commit", "-qm", "rule")
    assert rulemod.verify_rule_committed(tmp_path, tmp_path / "outputs/bakeoff") == []
    rule.write_text('{"edited": 1}')
    assert "differs from its committed version" in rulemod.verify_rule_committed(tmp_path, tmp_path / "outputs/bakeoff")[0]
    _git(tmp_path, "checkout", "--", "acceptance/bakeoff_rule.json")
    old = tmp_path / "outputs/bakeoff/earlier.json"
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    import os
    os.utime(old, (1_000_000_000, 1_000_000_000))                   # a result file made before the rule was committed
    assert "older than the commit of the rule" in rulemod.verify_rule_committed(tmp_path, tmp_path / "outputs/bakeoff")[0]


def test_the_committed_rule_file_is_valid_and_names_the_first_candidates():
    rule = rulemod.load_rule(ROOT)
    assert rule["seeds"] == [1, 2, 3] and {"kiss-icp", "rko-lio"} <= set(rule["candidates"])
    assert rule["real_time"]["min_real_time_factor"] > 0 and rule["tie"]["margin_m"] > 0


def _summary(root, stamp, cands, dev=False):
    d = root / stamp
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"dev": dev, "candidates": cands}))


def test_extra_check_wants_a_result_or_a_failure_with_error_text(tmp_path):
    from patrol_bakeoff.extra import check_extra
    row = {"ate_rmse": 0.3, "real_time_factor": 9.0, "cpu_cores": 0.5}
    res = tmp_path / "outputs/bakeoff"
    _summary(res, "20261124-100000", {"kiss-slam": {"1": row, "2": row, "3": row}})
    (tmp_path / "acceptance").mkdir()
    problems, status = check_extra(tmp_path, ["kiss-slam", "fast-lio2"], [1, 2, 3])
    assert status == {"kiss-slam": "result 20261124-100000"} and "fast-lio2: neither a result" in problems[0]
    (tmp_path / "acceptance/bakeoff_build_failures.json").write_text(json.dumps({"fast-lio2": {"command": "colcon build", "error_text": "  "}}))
    assert "no command or no error text" in check_extra(tmp_path, ["fast-lio2"], [1, 2, 3])[0][0]
    (tmp_path / "acceptance/bakeoff_build_failures.json").write_text(json.dumps({"fast-lio2": {"command": "colcon build", "error_text": "fatal error: x.h: No such file"}}))
    assert check_extra(tmp_path, ["kiss-slam", "fast-lio2"], [1, 2, 3]) == ([], {"kiss-slam": "result 20261124-100000", "fast-lio2": "build failure recorded"})


def test_extra_check_rejects_an_incomplete_result_and_ignores_dev_runs(tmp_path):
    from patrol_bakeoff.extra import check_extra
    row = {"ate_rmse": 0.3, "real_time_factor": 9.0, "cpu_cores": 0.5}
    res = tmp_path / "outputs/bakeoff"
    _summary(res, "20261124-100000", {"kiss-slam": {"1": row, "2": {**row, "ate_rmse": None}, "3": row}})
    _summary(res, "20261124-110000", {"fast-lio2": {"1": row, "2": row, "3": row}}, dev=True)
    problems, status = check_extra(tmp_path, ["kiss-slam", "fast-lio2"], [1, 2, 3])
    assert "lacks a complete row for seeds ['2']" in problems[0] or "lacks a complete row for seeds [2]" in problems[0]
    assert "fast-lio2: neither a result" in problems[1] and status == {}


def test_glim_step_is_triggered_only_when_every_candidate_is_inadequate_and_none_is_missing():
    rule = {**RULE, "max_useful_ate_m": 0.30}
    good = rulemod.decide({"a": {1: res(0.20), 2: res(0.20)}, "b": {1: res(0.50), 2: res(0.50)}}, rule)
    assert rulemod.glim_status(good, rule, ["a", "b"]) == "not triggered"
    bad = rulemod.decide({"a": {1: res(0.40), 2: res(0.40)}, "b": {1: res(0.50), 2: res(0.50)}}, rule)
    assert rulemod.glim_status(bad, rule, ["a", "b"]) == "triggered"
    assert rulemod.glim_status(bad, rule, ["a", "b", "c"]) == "undetermined: c without a result"
    slow = rulemod.decide({"a": {1: res(0.1, rtf=1.0), 2: res(0.1)}}, rule)
    assert rulemod.glim_status(slow, rule, ["a"]) == "triggered"
