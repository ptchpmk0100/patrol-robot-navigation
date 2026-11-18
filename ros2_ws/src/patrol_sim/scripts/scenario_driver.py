#!/usr/bin/env python3
"""Scenario driver (tickets 23, 24): moves the dynamic obstacles of a scenario through Gazebo's set_pose service. Harness side, like the
recorder: Gazebo transport only, no ROS, never part of the stack under test. Time is the simulation clock (gz topic /clock).
usage: scenario_driver.py --scenario scenario.json --out applied.json
"""
import argparse, json, math, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--rate-hz", type=float, default=20.0)
args = ap.parse_args()
sc = json.load(open(args.scenario))

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node


def mover_position(route, speed, t):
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


node = Node()
state = {"t": None, "placed": {}, "requests": 0, "failed": 0, "first_t": None, "robot": None, "trigger": {}}
lock = threading.Lock()
service = f"/world/{sc['world']}/set_pose"


def set_pose(name, x, y, z):
    req = Pose()
    req.name, req.position.x, req.position.y, req.position.z = name, x, y, z
    req.orientation.w = 1.0
    ok, rep = node.request(service, req, Pose, Boolean, 500)
    state["requests"] += 1
    if not (ok and rep.data):
        state["failed"] += 1
    return ok and rep.data


def on_clock(msg):
    with lock:
        state["t"] = msg.sim.sec + msg.sim.nsec * 1e-9


def on_pose(msg):
    for p in msg.pose:
        if p.name == "patrol_bot":
            t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
            q = p.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            with lock:
                prev = state["robot"]
                speed = None
                if prev and t > prev["t"]:
                    state["_s"] = math.dist((p.position.x, p.position.y), (prev["x"], prev["y"])) / (t - prev["t"])
                    speed = state["_s"]
                if prev is None or t - prev["t"] > 0.05 or speed is None:       # speed from samples at least 0.05 s apart
                    state["robot"] = {"t": t, "x": p.position.x, "y": p.position.y, "yaw": yaw, "speed": state.get("_s", 0.0)}


node.subscribe(Clock, "/clock", on_clock)
node.subscribe(Pose_V, f"/world/{sc['world']}/dynamic_pose/info", on_pose)
last = -1.0
prev_t = None
walk = {}
t_start = None
try:
    while True:
        time.sleep(1.0 / (args.rate_hz * 2))
        with lock:
            t = state["t"]
        if t is None or t - last < 1.0 / args.rate_hz:
            continue
        last = t
        if t_start is None:
            t_start = t
        dt = t - prev_t if prev_t is not None else 0.0
        prev_t = t
        for m in sc["movers"]:
            st = walk.setdefault(m["name"], {"tau": 0.0, "frozen": False, "pos": m["route"][0], "frozen_s": 0.0})
            if robot:
                d = math.dist((robot["x"], robot["y"]), st["pos"])
                if not st["frozen"] and d < m.get("yield_in", 1.3):
                    st["frozen"] = True
                elif st["frozen"] and d > m.get("yield_out", 1.6):
                    st["frozen"] = False
            if st["frozen"]:
                st["frozen_s"] += dt
            else:
                st["tau"] += dt                                  # walking time only advances while the mover is not yielding
            x, y = mover_position(m["route"], m["speed"], st["tau"])
            st["pos"] = [x, y]
            set_pose(m["name"], x, y, m["z"])
        with lock:
            robot = dict(state["robot"]) if state["robot"] else None
        for b in sc["blocks"]:
            if b["name"] in state["placed"] or t - t_start < b["t"]:
                continue
            if b["mode"] == "at_time":
                if robot and math.dist((robot["x"], robot["y"]), b["pose"][:2]) < b["min_robot_distance"]:
                    continue                                  # never on top of the robot: wait until it has moved away
                if set_pose(b["name"], *b["pose"]):
                    state["placed"][b["name"]] = round(t, 3)
            elif b["mode"] == "ahead" and robot and robot["speed"] >= b["min_speed"]:
                reach = b["robot_half_length"] + b["gap_m"] + b["size"][0] / 2
                x, y = robot["x"] + reach * math.cos(robot["yaw"]), robot["y"] + reach * math.sin(robot["yaw"])
                if set_pose(b["name"], x, y, 1.0):
                    state["placed"][b["name"]] = round(t, 3)
                    state["trigger"] = {"t": round(t, 3), "robot": robot, "blocker_pose": [x, y], "gap_m": b["gap_m"]}
except KeyboardInterrupt:
    pass
finally:
    json.dump({"yielded_s": {k: round(v["frozen_s"], 2) for k, v in walk.items()}, "placed": state["placed"], "trigger": state["trigger"], "requests": state["requests"], "failed_requests": state["failed"]},
              open(args.out, "w"))
