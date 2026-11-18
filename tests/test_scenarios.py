"""Dynamic scenarios (tickets 23, 24), seam S9: a written world folder + a scenario in, edited world / driver file / events out."""
import json
import math

import pytest

from patrol_worlds import generated as g
from patrol_worlds.scenarios import apply_scenario, mover_position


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
