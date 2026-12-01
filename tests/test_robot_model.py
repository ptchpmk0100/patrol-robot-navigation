"""The benchmark robot model (found during the phase 1 follow-up): what the evaluator can see must be everything that can touch an obstacle.

The first version had a contact sensor on the chassis only, while the wheels stick out 9 cm on each side of the 1.0 x 0.6 m body: a wheel
touching an obstacle was invisible to the evaluator, and Nav2's footprint (1.0 x 0.6) did not know about the wheels either.
"""
import re
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import yaml

from patrol_worlds import generated as g

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "ros2_ws/src/patrol_sim/models/patrol_bot/model.sdf"
NAV2 = ROOT / "ros2_ws/src/patrol_sim/config/nav2_patrol.yaml"


def _collisions(model):
    out = []
    for link in model.iter("link"):
        for c in link.findall("collision"):
            out.append((link.get("name"), c.get("name"), link, c))
    return out


def test_every_collision_of_the_robot_has_a_contact_sensor():
    model = ET.parse(MODEL).getroot().find("model")
    sensed = {s.find("contact/collision").text for s in model.iter("sensor") if s.get("type") == "contact"}
    missing = [c for _, c, _, _ in _collisions(model) if c not in sensed]
    assert missing == [], f"collisions the evaluator cannot see: {missing}"


def test_the_evaluators_robot_footprint_covers_the_wheels():
    model = ET.parse(MODEL).getroot().find("model")
    widest = 0.0
    for link_name, _, link, c in _collisions(model):
        pose = [float(v) for v in (link.findtext("pose") or "0 0 0 0 0 0").split()]
        geom = c.find("geometry")
        if geom.find("box") is not None:
            widest = max(widest, abs(pose[1]) + float(geom.findtext("box/size").split()[1]) / 2)
        elif geom.find("cylinder") is not None:                      # the wheels: axis along the link's z, turned by -90 degrees about x
            widest = max(widest, abs(pose[1]) + float(geom.findtext("cylinder/length")) / 2)
    assert g.ROBOT["half_width"] >= widest - 1e-9, (g.ROBOT["half_width"], widest)


@pytest.mark.parametrize("config", ["nav2_patrol.yaml", "campus_nav2.yaml"])
def test_nav2_plans_with_the_same_footprint_as_the_evaluator_judges(config):
    text = (NAV2.parent / config).read_text()
    # local and global costmap, and the collision monitor's approach polygon (it was left at 0.6 m wide when the costmaps were fixed)
    prints = re.findall(r'(?:footprint|points): "(\[\[.*?\]\])"', text)
    assert len(prints) == 3
    for p in prints:
        pts = eval(p)                                               # a literal list of corners
        assert max(abs(y) for _, y in pts) == g.ROBOT["half_width"] and max(abs(x) for x, _ in pts) == g.ROBOT["half_length"]
