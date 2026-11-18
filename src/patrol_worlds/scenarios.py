"""Dynamic scenarios on a generated world (tickets 23 and 24): moving obstacles, a corridor blocked after the mission starts, and an
obstacle that appears in front of the robot (emergency stop).

apply_scenario() edits a written world folder in place: it adds kinematic models to world.sdf (movers walk back and forth along a route;
the blocker waits below the floor until its time), writes scenario.json for the scenario driver (ros2_ws/src/patrol_sim/scripts/
scenario_driver.py, which moves the models through Gazebo's set_pose service) and adds "events" to mission.json for the evaluator
(a block event lets the evaluator decide which checkpoints became unreachable).
Kinds: {"kind": "movers"} uses the world's own moving_obstacles list (generate(..., moving=K)); a mover freezes while the robot is within
           1.3 m of it (centre to centre), so a collision means the robot drove into a standing person or cart, not the other way round;
       {"kind": "block", "t": 25.0, "x": ..., "size": [0.4, 2.0], "min_robot_distance": 2.5} places a blocker across the corridor at x at
           sim time t, or as soon as the robot is at least min_robot_distance away from it (never on top of the robot);
       {"kind": "appear_ahead", "t": 20.0, "gap_m": 1.0, "min_speed": 0.5, "size": [0.4, 0.8]} (emergency stop): after sim time t, as soon
           as the robot drives at least min_speed, an obstacle appears straight ahead of the robot with gap_m between the robot's front and
           the obstacle's near face; the driver records the trigger time, the robot's pose and speed and the obstacle pose.
"""
import json
import math
from pathlib import Path

MOVER_H = 1.7
YIELD_IN_M = 1.3     # a mover stops walking when the robot's centre is closer than this (a person who sees a robot coming does not walk into it)
YIELD_OUT_M = 1.6    # and walks on again when the robot is farther than this
HIDDEN_Z = -5.0


def _model(name, pose, size, h):
    return (f'    <model name="{name}">\n      <pose>{pose[0]} {pose[1]} {pose[2]} 0 0 0</pose>\n      <link name="link">\n        <kinematic>true</kinematic>\n'
            f'        <collision name="c"><geometry><box><size>{size[0]} {size[1]} {h}</size></box></geometry></collision>\n'
            f'        <visual name="v"><geometry><box><size>{size[0]} {size[1]} {h}</size></box></geometry></visual>\n      </link>\n    </model>\n')


def apply_scenario(world_dir, scenario):
    d = Path(world_dir)
    mission = json.loads((d / "mission.json").read_text())
    sdf = (d / "world.sdf").read_text()
    models, driver = "", {"world": mission["world"], "movers": [], "blocks": []}
    events = []
    if scenario["kind"] == "movers":
        for m in mission.get("moving_obstacles", []):
            models += _model(m["name"], [m["route"][0][0], m["route"][0][1], MOVER_H / 2], m["size"], MOVER_H)
            driver["movers"].append({"name": m["name"], "route": m["route"], "speed": m["speed"], "z": MOVER_H / 2,
                                     "yield_in": YIELD_IN_M, "yield_out": YIELD_OUT_M})
        if not driver["movers"]:
            raise ValueError("the world has no moving obstacles (generate it with moving >= 1)")
    elif scenario["kind"] == "block":
        size = scenario["size"]
        x, y = scenario["x"], scenario.get("y", 0.0)
        models += _model("blocker", [x, y, HIDDEN_Z], size, 2.0)
        driver["blocks"].append({"name": "blocker", "t": scenario["t"], "pose": [x, y, 1.0], "mode": "at_time",
                                 "min_robot_distance": scenario.get("min_robot_distance", 2.5)})
        events.append({"type": "block", "t": scenario["t"], "pose": [x, y, 0.0], "size": size})
    elif scenario["kind"] == "appear_ahead":
        size = scenario["size"]
        models += _model("blocker", [0.0, 0.0, HIDDEN_Z], size, 2.0)
        driver["blocks"].append({"name": "blocker", "t": scenario["t"], "mode": "ahead", "gap_m": scenario["gap_m"],
                                 "min_speed": scenario["min_speed"], "size": size, "robot_half_length": scenario.get("robot_half_length", 0.5)})
    else:
        raise ValueError(f"unknown scenario kind {scenario['kind']!r}")
    (d / "world.sdf").write_text(sdf.replace("  </world>", models + "  </world>"))
    (d / "scenario.json").write_text(json.dumps(driver, indent=1) + "\n")
    mission["events"] = events
    mission["scenario"] = scenario
    (d / "mission.json").write_text(json.dumps(mission, indent=1, sort_keys=True) + "\n")


def mover_position(route, speed, t):
    """Position at time t of a mover walking back and forth along the polyline `route` at `speed`."""
    seg = [math.dist(a, b) for a, b in zip(route, route[1:])]
    total = sum(seg)
    s = (speed * t) % (2 * total)
    if s > total:
        s = 2 * total - s
    for (a, b), L in zip(zip(route, route[1:]), seg):
        if s <= L:
            u = s / L if L else 0.0
            return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]
        s -= L
    return list(route[-1])
