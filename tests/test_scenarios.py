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
