#!/usr/bin/env python3
"""Scenario driver (tickets 23, 24): moves the dynamic obstacles of a scenario through Gazebo's set_pose service. Harness side, like the
recorder: Gazebo transport only, no ROS, never part of the stack under test. Time is the simulation clock (gz topic /clock).
usage: scenario_driver.py --scenario scenario.json --out applied.json
"""
import argparse, copy, json, math, signal, subprocess, sys, threading, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--rate-hz", type=float, default=20.0)
ap.add_argument("--request-process", action="store_true",
                help="send set_pose from pose_requester.py (needed where pose and clock arrive at hundreds of hertz)")
ap.add_argument("--avoid-robot-overlap", action="store_true",
                help="hold a mover step that would overlap the robot footprint")
args = ap.parse_args()
sc = json.load(open(args.scenario))

if args.avoid_robot_overlap:
    from patrol_worlds.campus_variants import mover_step_overlaps_robot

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


HOLD_S = 4.0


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


node = Node()
kidnapped = []
state = {"t": None, "placed": {}, "requests": 0, "failed": 0, "first_t": None, "robot": None, "trigger": {}}
lock = threading.Lock()
service = f"/world/{sc['world']}/set_pose"


requester = None
if args.request_process:
    requester = subprocess.Popen([sys.executable, str(Path(__file__).with_name("pose_requester.py")), service],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    if sc.get("blocks") or sc.get("kidnaps"):
        sys.exit("scenario driver: --request-process cannot confirm a move, so it is for movers only")


def set_pose(name, x, y, z, yaw=0.0):
    if requester is not None:                           # the outcome is counted by the requester, reported at the end
        try:
            requester.stdin.write(json.dumps({"name": name, "x": x, "y": y, "z": z, "yaw": yaw}) + "\n")
            requester.stdin.flush()
        except BrokenPipeError:
            state["requester_died"] = True
            return False
        return True
    req = Pose()
    req.name, req.position.x, req.position.y, req.position.z = name, x, y, z
    req.orientation.z, req.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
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


def _stop(signum, frame):
    raise KeyboardInterrupt                       # both signals end the loop through the same path, so the result file is always written


# A process started in the background by a non-interactive shell inherits "ignore SIGINT", and Python then keeps it ignored: the launch
# system's shutdown signal did nothing, the driver was killed after 5 s and wrote no result (estop: "obstacle never appeared").
signal.signal(signal.SIGINT, _stop)
signal.signal(signal.SIGTERM, _stop)
last = -1.0
prev_t = None
walk = {}
moved = {}
held_steps = {}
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
        with lock:
            robot = dict(state["robot"]) if state["robot"] else None      # read before the movers use it (it was read after: NameError in every run)
        for m in sc["movers"]:
            st = walk.setdefault(m["name"], new_walker(m))
            before = list(st["pos"])
            if args.avoid_robot_overlap and robot:
                candidate = copy.deepcopy(st)
                x, y = step_mover(candidate, m, [robot["x"], robot["y"]], dt)
                if math.dist(before, (x, y)) > 0.0 and mover_step_overlaps_robot(
                        (x, y), m["size"], (robot["x"], robot["y"], robot["yaw"])):
                    x, y = before
                    held_steps[m["name"]] = held_steps.get(m["name"], 0) + 1
                else:
                    st.clear()
                    st.update(candidate)
            else:
                x, y = step_mover(st, m, [robot["x"], robot["y"]] if robot else None, dt)
            moved[m["name"]] = moved.get(m["name"], 0.0) + math.dist(before, [x, y])
            set_pose(m["name"], x, y, m["z"])
        for k in sc.get("kidnaps", []):                       # ticket 36: teleport the robot (the odometry does not follow)
            if robot and not any(abs(d["t_planned"] - k["t"]) < 1e-9 for d in kidnapped) and t - t_start >= k["t"]:
                import random
                rng = random.Random(int(k["t"] * 1000))
                far = [c for c in k["candidates"] if math.dist(c[:2], (robot["x"], robot["y"])) >= k["min_jump_m"]]
                if far:
                    c = far[rng.randrange(len(far))]
                    if set_pose("patrol_bot", c[0], c[1], 0.15, c[2]):
                        kidnapped.append({"t_planned": k["t"], "t": round(t, 3), "from": [round(robot["x"], 3), round(robot["y"], 3), round(robot["yaw"], 3)], "to": c})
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
    if requester is not None:
        try:
            out, _ = requester.communicate(timeout=10)
            state.update(json.loads(out.strip().splitlines()[-1]))
        except (subprocess.TimeoutExpired, OSError, ValueError, IndexError):
            requester.kill()
            state.update({"requests": 0, "failed_requests": 0})        # no totals: the run reads as not having happened
    json.dump({"yielded_s": {k: round(v["frozen_s"], 2) for k, v in walk.items()}, "moved_m": {k: round(v, 2) for k, v in moved.items()}, "held_steps": held_steps, "placed": state["placed"], "kidnaps": kidnapped, "trigger": state["trigger"], "requests": state["requests"], "failed_requests": state["failed"]},
              open(args.out, "w"))
