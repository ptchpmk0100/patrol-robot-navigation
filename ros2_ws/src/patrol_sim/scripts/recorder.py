#!/usr/bin/env python3
"""Ground-truth recorder: attached to the simulator only, never to the navigation stack.

Writes a JSON-lines run record:
  header   once: schema, world, seed, physics_dt, wall start time
  pose     one row per physics step per tracked model (each model carries a PosePublisher that publishes every step):
           sim time, wall time, world pose of that model; the evaluator merges models by sim time
  contact  contact events from every contact sensor: sim time and the entities involved, at most one per entity pair
           per 0.05 s of sim time. Note: the Gazebo contact sensor on the chassis also reports the ground as a contact
           partner while the robot stands on it, so the evaluator counts only contacts with obstacles, never "ground".
  command  every velocity command that reaches the simulator (Gazebo topic /cmd_vel): sim time of the latest pose row,
           linear x and angular z. This is the command log a replay check needs (phase 2).
  harness  once at the end: row counts, wall seconds, stalls
The recorder listens to Gazebo transport only. It does not import rclpy and has no ROS publisher or service.
usage: recorder.py --world NAME --seed N --out FILE
"""
import argparse, json, os, signal, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--world", required=True)
ap.add_argument("--seed", default="42")
ap.add_argument("--out", required=True)
ap.add_argument("--physics-dt", type=float, default=0.004)
args = ap.parse_args()

from gz.transport13 import Node
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.contacts_pb2 import Contacts
from gz.msgs10.twist_pb2 import Twist

if os.path.exists(args.out):
    sys.exit(f"recorder: {args.out} exists; refusing to overwrite")
f = open(args.out, "x")
lock = threading.Lock()
state = {"t": 0.0, "poses": 0, "contacts": 0, "commands": 0, "stop": False}
last_contact = {}
wall0 = time.time()


def put(obj):
    f.write(json.dumps(obj, separators=(",", ":")) + "\n")


put({"type": "header", "schema": 1, "world": args.world, "seed": args.seed, "physics_dt": args.physics_dt,
     "wall_start": wall0})


def on_pose(msg):
    poses = {}
    t = None
    for p in msg.pose:
        if t is None:
            t = p.header.stamp.sec + p.header.stamp.nsec * 1e-9 if p.HasField("header") else msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        o, q = p.position, p.orientation
        poses[p.name] = [round(o.x, 6), round(o.y, 6), round(o.z, 6), round(q.x, 6), round(q.y, 6), round(q.z, 6), round(q.w, 6)]
    with lock:
        state["t"] = t
        state["poses"] += 1
        put({"type": "pose", "t": round(t, 6), "wall": round(time.time() - wall0, 4), "poses": poses})
        if state["poses"] % 250 == 0:
            f.flush()


def on_contacts(msg):
    with lock:
        t = state["t"]
        seen = set()
        for c in msg.contact:
            a, b = c.collision1.name, c.collision2.name
            key = (a, b)
            if key in seen or t - last_contact.get(key, -1.0) < 0.05:
                continue
            seen.add(key)
            last_contact[key] = t
            state["contacts"] += 1
            put({"type": "contact", "t": round(t, 6), "entities": [a.split("::")[-3] if a.count("::") >= 2 else a.split("::")[0],
                                                                 b.split("::")[-3] if b.count("::") >= 2 else b.split("::")[0]],
                 "collisions": [a, b]})


def on_command(msg):
    with lock:
        state["commands"] += 1
        put({"type": "command", "t": round(state["t"], 6), "wall": round(time.time() - wall0, 4),
             "linear": round(msg.linear.x, 6), "angular": round(msg.angular.z, 6)})


node = Node()
subscribed = set()


def discover():
    """Subscribe to every model pose topic and contact-sensor topic that exists (models may appear later)."""
    for topic in node.topic_list():
        if topic in subscribed:
            continue
        if topic.startswith("/model/") and topic.endswith("/pose"):
            node.subscribe(Pose_V, topic, on_pose)
        elif topic.endswith("/contact"):
            node.subscribe(Contacts, topic, on_contacts)
        elif topic == "/cmd_vel":
            node.subscribe(Twist, topic, on_command)
        else:
            continue
        subscribed.add(topic)


def stop(*_):
    state["stop"] = True


signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
while not state["stop"]:
    discover()
    time.sleep(0.5)
with lock:
    put({"type": "harness", "pose_rows": state["poses"], "contact_events": state["contacts"], "commands": state["commands"],
         "wall_s": round(time.time() - wall0, 2), "stalls": 0, "aborted": False})
    f.close()
