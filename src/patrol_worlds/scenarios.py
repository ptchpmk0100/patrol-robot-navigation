"""Dynamic scenarios on a generated world (tickets 23 and 24): moving obstacles, a corridor blocked after the mission starts, and an
obstacle that appears in front of the robot (emergency stop).

apply_scenario() edits a written world folder in place: it adds kinematic models to world.sdf (movers walk back and forth along a route;
the blocker waits below the floor until its time), writes scenario.json for the scenario driver (ros2_ws/src/patrol_sim/scripts/
scenario_driver.py, which moves the models through Gazebo's set_pose service) and adds "events" to mission.json for the evaluator
(a block event lets the evaluator decide which checkpoints became unreachable).
Kinds: {"kind": "movers"} uses the world's own moving_obstacles list (generate(..., moving=K)); each walks back and forth across the hall.
           A mover freezes while the robot is within 1.3 m of it (centre to centre), so a collision means the robot drove into a standing
           person or cart, not the other way round; one that has been in a waiting robot's way for HOLD_S seconds steps aside to the end of
           its route (the first version froze for good and made both sides wait for ever: ticket 23, full run);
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
HOLD_S = 4.0          # a mover that has stood in front of a waiting robot this long steps aside (to the end of its route)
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
    elif scenario["kind"] == "kidnap":
        # ticket 36: the robot is picked up and put down somewhere else; the wheels, the IMU and the odometry know nothing about it.
        # "candidates" are free poses [x, y, yaw] of the world (the caller takes them from the room stops); the driver picks one at least
        # min_jump_m from where the robot is at that time, with a generator seeded by the event time, so the same scenario always picks the same place.
        driver["kidnaps"] = [{"t": t, "candidates": scenario["candidates"], "min_jump_m": scenario.get("min_jump_m", 4.0)} for t in scenario["times"]]
        events.extend({"type": "kidnap", "t": t} for t in scenario["times"])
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


def new_walker(m):
    return {"tau": 0.0, "frozen": False, "pos": list(m["route"][0]), "frozen_s": 0.0, "hold_s": 0.0, "retreat": None}


def step_mover(st, m, robot, dt):
    """One time step of a mover: walks its route, stops while the robot is close, and steps aside to the end of its route that is
    farther from the robot when the robot has had to wait for HOLD_S seconds (a person standing in the way of a waiting robot moves)."""
    route, v = m["route"], m["speed"]
    if robot:
        d = math.dist(robot, st["pos"])
        if not st["frozen"] and d < m.get("yield_in", 1.3):
            st["frozen"] = True
        elif st["frozen"] and d > m.get("yield_out", 1.6):
            st["frozen"], st["hold_s"], st["retreat"] = False, 0.0, None
    if not st["frozen"]:
        st["tau"] += dt                                      # walking time only advances while the mover is not yielding
        st["pos"] = mover_position(route, v, st["tau"])
        return st["pos"]
    st["frozen_s"] += dt
    st["hold_s"] += dt
    ends = [route[0], route[-1]]
    if st["retreat"] is None and st["hold_s"] > HOLD_S and robot and min(math.dist(st["pos"], e) for e in ends) > 0.05:
        st["retreat"] = list(max(ends, key=lambda e: math.dist(robot, e)))        # in the way, not yet aside: go to the far end
    if st["retreat"] is not None:
        left = math.dist(st["pos"], st["retreat"])
        if left <= v * dt:
            st["pos"] = list(st["retreat"])
            st["tau"] = 0.0 if st["retreat"] == list(route[0]) else sum(math.dist(a, b) for a, b in zip(route, route[1:])) / v
            st["retreat"] = None
        else:
            st["pos"] = [st["pos"][0] + (st["retreat"][0] - st["pos"][0]) * v * dt / left, st["pos"][1] + (st["retreat"][1] - st["pos"][1]) * v * dt / left]
    return st["pos"]
