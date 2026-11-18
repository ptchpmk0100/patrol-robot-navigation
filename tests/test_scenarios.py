"""Dynamic scenarios (tickets 23, 24), seam S9: a written world folder + a scenario in, edited world / driver file / events out."""
import json
import math

import pytest

from patrol_worlds import generated as g
from patrol_worlds.scenarios import HOLD_S, apply_scenario, mover_position, new_walker, step_mover


def test_mover_walks_back_and_forth_at_its_speed():
    route = [[0.0, 0.0], [4.0, 0.0]]
    assert mover_position(route, 0.5, 0.0) == [0.0, 0.0]
    assert mover_position(route, 0.5, 4.0) == [2.0, 0.0]
    assert mover_position(route, 0.5, 8.0) == [4.0, 0.0]          # reaches the end after 8 s
    assert mover_position(route, 0.5, 12.0) == pytest.approx([2.0, 0.0])    # and walks back
    assert mover_position(route, 0.5, 16.0) == pytest.approx([0.0, 0.0])


def test_mover_follows_a_polyline():
    route = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]]
    assert mover_position(route, 1.0, 3.0) == pytest.approx([2.0, 1.0])


def test_movers_scenario_adds_one_kinematic_model_per_mover(tmp_path):
    w = g.generate(9, moving=2)
    d = g.write_world(w, tmp_path)
    base = (d / "world.sdf").read_text()
    apply_scenario(d, {"kind": "movers"})
    sdf = (d / "world.sdf").read_text()
    assert sdf.count("<kinematic>true</kinematic>") == 2 and '<model name="mover0">' in sdf and '<model name="mover1">' in sdf
    assert sdf.replace(sdf[sdf.index('    <model name="mover0">'):sdf.index("  </world>")], "") == base
    drv = json.loads((d / "scenario.json").read_text())
    assert drv["world"] == w["name"] and [m["name"] for m in drv["movers"]] == ["mover0", "mover1"] and drv["blocks"] == []
    assert json.loads((d / "mission.json").read_text())["scenario"] == {"kind": "movers"}


def test_movers_scenario_needs_a_world_with_movers(tmp_path):
    d = g.write_world(g.generate(9), tmp_path)
    with pytest.raises(ValueError):
        apply_scenario(d, {"kind": "movers"})


def test_block_scenario_hides_the_blocker_until_its_time_and_tells_the_evaluator(tmp_path):
    d = g.write_world(g.generate(9), tmp_path)
    apply_scenario(d, {"kind": "block", "t": 25.0, "x": -3.0, "size": [0.4, 2.0]})
    sdf = (d / "world.sdf").read_text()
    assert '<model name="blocker">' in sdf and "<pose>-3.0 0.0 -5.0 0 0 0</pose>" in sdf          # under the floor
    drv = json.loads((d / "scenario.json").read_text())
    assert drv["blocks"] == [{"name": "blocker", "t": 25.0, "pose": [-3.0, 0.0, 1.0], "mode": "at_time", "min_robot_distance": 2.5}]
    ev = json.loads((d / "mission.json").read_text())["events"]
    assert ev == [{"type": "block", "t": 25.0, "pose": [-3.0, 0.0, 0.0], "size": [0.4, 2.0]}]


def test_unknown_kind_is_refused(tmp_path):
    d = g.write_world(g.generate(9), tmp_path)
    with pytest.raises(ValueError):
        apply_scenario(d, {"kind": "earthquake"})


def test_appear_ahead_scenario_writes_a_driver_entry_with_the_gap(tmp_path):
    d = g.write_world(g.generate(9), tmp_path)
    apply_scenario(d, {"kind": "appear_ahead", "t": 20.0, "gap_m": 1.0, "min_speed": 0.5, "size": [0.4, 0.8]})
    b = json.loads((d / "scenario.json").read_text())["blocks"][0]
    assert b["mode"] == "ahead" and b["gap_m"] == 1.0 and b["min_speed"] == 0.5 and b["robot_half_length"] == 0.5
    assert json.loads((d / "mission.json").read_text())["events"] == []        # an e-stop obstacle is not an unreachability event


# a mover that gives way: it stops for a robot that comes close, and steps aside if the robot waits for it (ticket 23)
CROSS = {"route": [[5.0, -0.7], [5.0, 0.7]], "speed": 0.4, "yield_in": 1.3, "yield_out": 1.6}


def run(m, robot_at, seconds, dt=0.1, st=None):
    st = st or new_walker(m)
    for _ in range(round(seconds / dt)):
        step_mover(st, m, robot_at, dt)
    return st


def test_a_mover_walks_its_route_while_the_robot_is_far_away():
    st = run(CROSS, [-5.0, 0.0], 2.0)
    assert st["pos"] == pytest.approx([5.0, -0.7 + 0.8], abs=0.02) and st["frozen_s"] == 0.0


def test_a_mover_stops_for_a_robot_that_comes_within_the_yield_distance():
    st = run(CROSS, [4.2, 0.0], 1.0)                 # robot 0.8 m from the route line, 1.06 m from the mover at the side: it stands still
    assert st["frozen"] and st["pos"] == pytest.approx([5.0, -0.7])


def test_a_mover_in_the_middle_of_the_hall_steps_aside_after_the_hold_time():
    st = new_walker(CROSS)
    st["tau"], st["pos"] = 0.7 / 0.4, [5.0, 0.0]     # standing in the middle of the hall
    run(CROSS, [3.9, 0.0], HOLD_S + 0.5, st=st)      # the robot waits 1.1 m away; the hall is blocked, so the person moves
    assert st["retreat"] is not None
    run(CROSS, [3.9, 0.0], 3.0, st=st)
    assert abs(st["pos"][1]) == pytest.approx(0.7) and st["retreat"] is None and st["frozen"]      # at the side, out of the robot's way


def test_stepping_aside_never_moves_toward_the_robot_and_the_hall_is_free_afterwards():
    robot = [3.9, 0.0]
    st = new_walker(CROSS)
    st["tau"], st["pos"] = 0.7 / 0.4, [5.0, 0.0]
    gaps = []
    for _ in range(round((HOLD_S + 5.0) / 0.1)):
        step_mover(st, CROSS, robot, 0.1)
        gaps.append(math.dist(robot, st["pos"]))
    assert all(b >= a - 1e-9 for a, b in zip(gaps, gaps[1:]))
    assert abs(st["pos"][1]) >= 0.7 - 1e-6


def test_a_mover_at_the_side_of_the_hall_stays_put_while_the_robot_waits():
    st = run(CROSS, [4.2, 0.0], HOLD_S + 5.0)         # already aside: it must not walk across the hall in front of the robot
    assert st["pos"] == pytest.approx([5.0, -0.7]) and st["retreat"] is None


def test_a_mover_walks_on_again_when_the_robot_has_gone_past():
    st = run(CROSS, [4.2, 0.0], 2.0)
    assert st["frozen"]
    run(CROSS, [8.0, 0.0], 1.0, st=st)
    assert not st["frozen"] and st["pos"] != pytest.approx([5.0, -0.7])


def test_the_driver_script_uses_the_same_mover_logic_as_the_tested_module():
    import ast, pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    def fn(path, name):
        tree = ast.parse(path.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        if ast.get_docstring(node):
            node.body = node.body[1:]                      # the docstrings may differ, the code may not
        return ast.dump(node)
    drv = root / "ros2_ws/src/patrol_sim/scripts/scenario_driver.py"
    mod = root / "src/patrol_worlds/scenarios.py"
    for name in ("mover_position", "new_walker", "step_mover"):
        assert fn(drv, name) == fn(mod, name), name
    assert "HOLD_S = " + str(HOLD_S) in drv.read_text()


STUB_GZ = {
    "gz/__init__.py": "",
    "gz/msgs10/__init__.py": "",
    "gz/msgs10/boolean_pb2.py": "class Boolean:\n    def __init__(self, data=False):\n        self.data = data\n",
    "gz/msgs10/clock_pb2.py": "class _T:\n    sec = 0\n    nsec = 0\nclass Clock:\n    def __init__(self):\n        self.sim = _T()\n",
    "gz/msgs10/pose_pb2.py": ("class _V:\n    x = y = z = w = 0.0\n"
                              "class Pose:\n    def __init__(self):\n        self.name = ''\n        self.position = _V()\n        self.orientation = _V()\n"),
    "gz/msgs10/pose_v_pb2.py": "class _S:\n    sec = 0\n    nsec = 0\nclass _H:\n    def __init__(self):\n        self.stamp = _S()\nclass Pose_V:\n    def __init__(self):\n        self.header = _H()\n        self.pose = []\n",
    "gz/transport13.py": '''import json, os, signal, threading, time
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V


class Node:
    """Stand-in for Gazebo transport: a clock that runs 20 s of simulated time, a robot standing at ROBOT_XY, set_pose calls logged."""
    def __init__(self):
        self.subs = {}
        self.log = open(os.environ["STUB_LOG"], "w")
        self.started = False

    def subscribe(self, cls, topic, cb):
        self.subs[topic] = cb
        if len(self.subs) == 2 and not self.started:
            self.started = True
            threading.Thread(target=self._feed, daemon=True).start()

    def _feed(self):
        x, y = [float(v) for v in os.environ["ROBOT_XY"].split(",")]
        for i in range(1, 401):
            p = Pose()
            p.name, p.position.x, p.position.y, p.orientation.w = "patrol_bot", x, y, 1.0
            pv = Pose_V()
            pv.header.stamp.sec, pv.header.stamp.nsec = divmod(i * 50_000_000, 1_000_000_000)
            pv.pose = [p]
            self.subs[[t for t in self.subs if "clock" not in t][0]](pv)
            c = Clock()
            c.sim.sec, c.sim.nsec = divmod(i * 50_000_000, 1_000_000_000)
            self.subs["/clock"](c)
            time.sleep(0.01)
        time.sleep(0.2)
        os.kill(os.getpid(), getattr(signal, os.environ.get("STUB_SIGNAL", "SIGINT")))

    def request(self, service, req, req_cls, rep_cls, timeout):
        self.log.write(json.dumps([req.name, req.position.x, req.position.y]) + "\\n")
        self.log.flush()
        return True, Boolean(True)
''',
}


def _run_driver(tmp_path, scenario, robot_xy, sig="SIGINT", ignore_sigint=False):
    import os, pathlib, signal, subprocess, sys
    root = pathlib.Path(__file__).resolve().parents[1]
    for rel, text in STUB_GZ.items():
        f = tmp_path / "stub" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    (tmp_path / "scenario.json").write_text(json.dumps(scenario))
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "stub"), "STUB_LOG": str(tmp_path / "calls.jsonl"), "ROBOT_XY": robot_xy, "STUB_SIGNAL": sig}
    r = subprocess.run([sys.executable, str(root / "ros2_ws/src/patrol_sim/scripts/scenario_driver.py"), "--scenario", str(tmp_path / "scenario.json"),
                        "--out", str(tmp_path / "applied.json")], env=env, capture_output=True, text=True, timeout=60,
                       preexec_fn=(lambda: signal.signal(signal.SIGINT, signal.SIG_IGN)) if ignore_sigint else None)
    calls = [json.loads(l) for l in (tmp_path / "calls.jsonl").read_text().splitlines()]
    return r, json.loads((tmp_path / "applied.json").read_text()), calls


MOVER = {"name": "mover0", "route": [[0.0, 5.0], [0.0, -5.0]], "speed": 1.0, "z": 0.9}


def test_the_driver_runs_its_main_loop_and_the_movers_actually_walk(tmp_path):
    # tickets 23/26b: a NameError on the first loop pass killed the driver in every movers run and nobody saw it, because the mover then
    # simply stood still and the robot "passed". Run the real script against a stand-in for Gazebo transport and look at what it does.
    r, applied, calls = _run_driver(tmp_path, {"world": "w", "movers": [MOVER], "blocks": []}, "20.0,20.0")
    assert "Traceback" not in r.stderr, r.stderr[-600:]
    assert applied["moved_m"]["mover0"] > 8.0, applied
    ys = [c[2] for c in calls if c[0] == "mover0"]
    assert len(ys) > 50 and max(ys) - min(ys) > 8.0


def test_the_driver_holds_a_mover_still_while_the_robot_is_close(tmp_path):
    r, applied, calls = _run_driver(tmp_path, {"world": "w", "movers": [{**MOVER, "route": [[0.0, 0.0], [0.0, 10.0]]}], "blocks": []}, "0.0,0.5")
    assert "Traceback" not in r.stderr, r.stderr[-600:]
    assert applied["yielded_s"]["mover0"] > 5.0


@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM"])
def test_the_driver_writes_its_result_even_when_started_with_sigint_ignored(tmp_path, sig):
    # a background job of a non-interactive shell ignores SIGINT, and ros2 launch stops its nodes with SIGINT, then SIGTERM after 5 s:
    # the driver used to die without writing scenario_applied.json (the estop check then read "the obstacle never appeared")
    r, applied, calls = _run_driver(tmp_path, {"world": "w", "movers": [MOVER], "blocks": []}, "20.0,20.0", sig=sig, ignore_sigint=True)
    assert "Traceback" not in r.stderr.replace("KeyboardInterrupt", ""), r.stderr[-600:]
    assert applied["moved_m"]["mover0"] > 8.0
