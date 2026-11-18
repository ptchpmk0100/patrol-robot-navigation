"""Evaluator v0 (ticket 15). Seam S1: mission spec and run record in, verdict out.

Expected values are literals worked out from the geometry, not recomputed by the evaluator's own formulas.
The robot footprint is 1.0 m x 0.6 m (half sizes 0.5 and 0.3); the checkpoint and dock radius is 0.5 m.
"""
import hashlib, json, math, os, stat, subprocess, sys
from pathlib import Path

import pytest

from patrol_eval import evaluate

DT = 0.02
SPEC = {
    "schema": 1, "world": "explicit", "seed": 42, "start_pose": [0.0, 0.0, 0.0],
    "robot": {"name": "patrol_bot", "half_length": 0.5, "half_width": 0.3},
    "checkpoints": [
        {"id": "A", "position": [2.0, 0.0], "radius": 0.5, "inspect_s": 1.0, "optional": False},
        {"id": "B", "position": [2.0, 2.0], "radius": 0.5, "inspect_s": 1.0, "optional": False},
    ],
    "dock": {"position": [0.0, 0.0], "radius": 0.5},
    "obstacles": [{"name": "box", "pose": [10.0, 10.0, 0.0], "size": [1.0, 1.0]}],
    "fault_script": None, "stack": "baseline", "time_limit_s": 60.0,
}


def spec(**over):
    s = json.loads(json.dumps(SPEC)); s.update(over); return s


def leg(p, q, speed=1.0):
    """Poses moving in a straight line from p to q at constant speed, one row per DT."""
    d = math.dist(p, q); n = max(1, round(d / speed / DT)); yaw = math.atan2(q[1] - p[1], q[0] - p[0])
    return [(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n, yaw) for i in range(1, n + 1)]


def dwell(p, seconds, yaw=0.0):
    return [(p[0], p[1], yaw)] * round(seconds / DT)


def patrol(order=("A", "B")):
    pts = {"A": (2.0, 0.0), "B": (2.0, 2.0)}
    path, cur = [(0.0, 0.0, 0.0)], (0.0, 0.0)
    for k in order:
        path += leg(cur, pts[k]) + dwell(pts[k], 1.0); cur = pts[k]
    return path + leg(cur, (0.0, 0.0)) + dwell((0.0, 0.0), 1.0)


def write_record(path, poses, contacts=(), harness=True, aborted=False, cut=False):
    lines = [{"type": "header", "schema": 1, "world": "explicit", "seed": "42", "physics_dt": 0.004}]
    for i, (x, y, yaw) in enumerate(poses):
        lines.append({"type": "pose", "t": round(i * DT, 6), "wall": 0.0,
                      "poses": {"patrol_bot": [x, y, 0.15, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]}})
    for t, other in contacts:
        lines.append({"type": "contact", "t": t, "entities": ["patrol_bot", other], "collisions": []})
    lines.sort(key=lambda l: l.get("t", -1))
    if harness:
        lines.append({"type": "harness", "pose_rows": len(poses), "contact_events": len(contacts), "wall_s": 1.0,
                      "stalls": 0, "aborted": aborted})
    text = "\n".join(json.dumps(l) for l in lines) + "\n"
    if cut:
        text = text[: len(text) - 40]
    Path(path).write_text(text)
    return Path(path)


@pytest.fixture
def run(tmp_path):
    def go(poses, spec_=None, **kw):
        rec = write_record(tmp_path / "run_record.jsonl", poses, **kw)
        return evaluate(spec_ or SPEC, rec)
    return go


def test_clean_patrol_passes(run):
    v = run(patrol())
    assert v["pass"] is True and v["reasons"] == []
    assert v["visited_order"] == ["A", "B"] and v["in_order"] is True
    assert v["collisions"] == 0 and v["dock_reached"] is True and v["failed_start"] is False
    assert v["mission_time"] == pytest.approx(8.33, abs=0.1)   # 2 + 1 + 2 + 1 s plus 2.33 s to the dock radius


def test_contact_with_obstacle_is_a_collision(run):
    v = run(patrol(), contacts=[(3.0, "box")])
    assert v["collisions"] == 1 and v["pass"] is False and "collision" in v["reasons"]


def test_contact_with_ground_is_not_a_collision(run):
    v = run(patrol(), contacts=[(1.0, "ground"), (1.05, "ground")])
    assert v["collisions"] == 0 and v["pass"] is True


def test_one_long_touch_is_one_collision_and_two_touches_are_two(run):
    one = run(patrol(), contacts=[(3.0 + 0.05 * i, "box") for i in range(10)])
    two = run(patrol(), contacts=[(3.0, "box"), (3.05, "box"), (5.0, "box")])
    assert one["collisions"] == 1 and two["collisions"] == 2


def test_missed_checkpoint_fails_with_a_reason(run):
    poses = leg((0.0, 0.0), (2.0, 0.0)) + dwell((2.0, 0.0), 1.0) + leg((2.0, 0.0), (0.0, 0.0)) + dwell((0.0, 0.0), 1.0)
    v = run(poses)
    assert v["pass"] is False and v["visited_order"] == ["A"]
    assert v["skipped"] == [{"id": "B", "reason": "not_visited"}]


def test_visiting_in_the_wrong_order_fails(run):
    v = run(patrol(order=("B", "A")))
    assert v["visited_order"] == ["B", "A"] and v["in_order"] is False and v["pass"] is False


def test_driving_through_a_checkpoint_without_stopping_does_not_inspect_it(run):
    s = spec(checkpoints=[dict(SPEC["checkpoints"][0], inspect_s=2.0), SPEC["checkpoints"][1]])
    poses = leg((0.0, 0.0), (4.0, 0.0)) + leg((4.0, 0.0), (2.0, 2.0)) + leg((2.0, 2.0), (0.0, 0.0))
    v = run(poses, spec_=s)
    assert "A" not in v["visited_order"] and v["pass"] is False


def test_optional_checkpoint_may_be_skipped(run):
    s = spec(checkpoints=[SPEC["checkpoints"][0], dict(SPEC["checkpoints"][1], optional=True)])
    poses = leg((0.0, 0.0), (2.0, 0.0)) + dwell((2.0, 0.0), 1.0) + leg((2.0, 0.0), (0.0, 0.0)) + dwell((0.0, 0.0), 1.0)
    v = run(poses, spec_=s)
    assert v["pass"] is True and v["skipped"] == [{"id": "B", "reason": "not_visited"}]


def test_a_robot_that_never_moves_is_a_failed_start(run):
    v = run(dwell((0.0, 0.0), 30.0))
    assert v["failed_start"] is True and v["pass"] is False and "failed_start" in v["reasons"]


def test_a_record_without_robot_poses_is_a_failed_start(run):
    v = run([])
    assert v["failed_start"] is True and v["pass"] is False


def test_record_without_harness_section_is_truncated(run):
    v = run(patrol(), harness=False)
    assert v["truncated"] is True and v["pass"] is False and "record_truncated" in v["reasons"]


def test_record_cut_in_the_middle_of_a_line_is_truncated(run):
    v = run(patrol(), cut=True)
    assert v["truncated"] is True and v["pass"] is False


def test_aborted_run_fails(run):
    v = run(patrol(), aborted=True)
    assert v["pass"] is False and "aborted" in v["reasons"]


def test_dock_reached_after_the_time_limit_fails(run):
    v = run(patrol(), spec_=spec(time_limit_s=5.0))
    assert v["pass"] is False and "time_limit" in v["reasons"]


def test_minimum_clearance_is_the_gap_between_robot_footprint_and_obstacle(run):
    # robot top edge at y = 0.3; the box spans y = 0.8 .. 1.8 above the path, so the gap is 0.5 m
    s = spec(obstacles=[{"name": "box", "pose": [1.0, 1.3, 0.0], "size": [1.0, 1.0]}])
    poses = leg((0.0, 0.0), (2.0, 0.0)) + dwell((2.0, 0.0), 1.0) + leg((2.0, 0.0), (0.0, 0.0)) + dwell((0.0, 0.0), 1.0)
    v = run(poses, spec_=s)
    assert v["min_clearance"] == pytest.approx(0.5, abs=0.01)


def test_the_evaluator_does_not_import_the_navigation_stack():
    code = "import patrol_eval, sys; bad=[m for m in sys.modules if m.split('.')[0] in ('rclpy','mobile_fusion','gz','mujoco')]; print(bad)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH="src"))
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def test_evaluating_a_read_only_record_leaves_it_untouched(tmp_path):
    rec = write_record(tmp_path / "run_record.jsonl", patrol())
    before = hashlib.sha256(rec.read_bytes()).hexdigest()
    rec.chmod(stat.S_IRUSR)
    try:
        v = evaluate(SPEC, rec)
    finally:
        rec.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert v["pass"] is True and hashlib.sha256(rec.read_bytes()).hexdigest() == before


def test_command_line_prints_the_verdict_and_exit_code_follows_pass(tmp_path):
    rec = write_record(tmp_path / "run_record.jsonl", patrol())
    sp = tmp_path / "spec.json"; sp.write_text(json.dumps(SPEC))
    env = dict(os.environ, PYTHONPATH="src")
    ok = subprocess.run([sys.executable, "-m", "patrol_eval", str(sp), str(rec)], capture_output=True, text=True, env=env)
    assert ok.returncode == 0 and json.loads(ok.stdout)["pass"] is True
    bad = write_record(tmp_path / "run_record2.jsonl", patrol(), contacts=[(3.0, "box")])
    no = subprocess.run([sys.executable, "-m", "patrol_eval", str(sp), str(bad)], capture_output=True, text=True, env=env)
    assert no.returncode == 1 and json.loads(no.stdout)["collisions"] == 1


def test_mission_time_moving_leaves_out_an_idle_hold_before_the_first_motion(run):
    idle = dwell((0.0, 0.0), 5.0)                      # 5 s standing at the dock before the mission starts
    v = run(idle + patrol())
    w = run(patrol())
    assert v["mission_time"] == pytest.approx(w["mission_time"] + 5.0, abs=0.05)
    assert v["mission_time_moving"] == pytest.approx(w["mission_time_moving"], abs=0.05)
    assert v["mission_time_moving"] == pytest.approx(8.3, abs=0.2)
    assert run([(0.0, 0.0, 0.0)] * 50)["mission_time_moving"] is None


ROOM = [{"name": "w_w", "pose": [-3.0, 1.5, 0.0], "size": [0.2, 9.4]}, {"name": "w_e", "pose": [8.0, 1.5, 0.0], "size": [0.2, 9.4]},
        {"name": "w_s", "pose": [2.5, -3.0, 0.0], "size": [11.2, 0.2]}, {"name": "w_n", "pose": [2.5, 6.0, 0.0], "size": [11.2, 0.2]}]


def test_a_block_event_makes_the_cut_off_checkpoint_unreachable_not_missed(run):
    # a wall across y = 1 from x = -1 to 5 appears at t = 1 s, after the robot has left the dock and before it reaches B (above the wall)
    s = spec(obstacles=ROOM, events=[{"type": "block", "t": 1.0, "pose": [2.5, 1.0, 0.0], "size": [11.0, 0.4]}])
    poses = [(0.0, 0.0, 0.0)] + leg((0.0, 0.0), (2.0, 0.0)) + dwell((2.0, 0.0), 1.0) + leg((2.0, 0.0), (0.0, 0.0)) + dwell((0.0, 0.0), 1.0)
    v = run(poses, s)
    assert v["unreachable"] == ["B"] and v["skipped"] == [{"id": "B", "reason": "unreachable"}]
    assert v["pass"] is True and v["visited_order"] == ["A"] and v["dock_reached"] is True and v["dock_unreachable"] is False


def test_without_the_event_the_same_run_misses_checkpoint_b(run):
    poses = [(0.0, 0.0, 0.0)] + leg((0.0, 0.0), (2.0, 0.0)) + dwell((2.0, 0.0), 1.0) + leg((2.0, 0.0), (0.0, 0.0)) + dwell((0.0, 0.0), 1.0)
    v = run(poses)
    assert "checkpoint_not_visited" in v["reasons"] and v["unreachable"] == []


def test_a_checkpoint_visited_before_the_block_is_never_unreachable(run):
    s = spec(obstacles=ROOM, events=[{"type": "block", "t": 30.0, "pose": [2.5, 1.0, 0.0], "size": [11.0, 0.4]}])
    v = run(patrol(), s)                                              # A and B are done long before 30 s
    assert v["unreachable"] == [] and v["pass"] is True


def test_a_block_that_still_leaves_a_way_around_does_not_excuse_a_missed_checkpoint(run):
    s = spec(obstacles=ROOM, events=[{"type": "block", "t": 1.0, "pose": [2.0, 1.0, 0.0], "size": [1.0, 0.4]}])      # a short wall: B is reachable around it
    poses = [(0.0, 0.0, 0.0)] + leg((0.0, 0.0), (2.0, 0.0)) + dwell((2.0, 0.0), 1.0) + leg((2.0, 0.0), (0.0, 0.0)) + dwell((0.0, 0.0), 1.0)
    v = run(poses, s)
    assert v["unreachable"] == [] and "checkpoint_not_visited" in v["reasons"]


def test_dock_unreachable_after_a_block_is_recorded_and_not_a_missed_dock(run):
    s = spec(obstacles=ROOM, events=[{"type": "block", "t": 5.0, "pose": [1.0, 1.5, 0.0], "size": [0.4, 9.0]}])      # a wall between A and the dock
    poses = [(0.0, 0.0, 0.0)] + leg((0.0, 0.0), (2.0, 0.0)) + dwell((2.0, 0.0), 1.0) + dwell((2.0, 0.0), 3.0)
    v = run(poses, s)
    assert v["dock_unreachable"] is True and "dock_not_reached" not in v["reasons"]
