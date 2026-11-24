#!/usr/bin/env python3
"""Harness-side process killer (ticket 37): at simulated time T, send SIGKILL to every process whose name starts with NAME, then write what it did.
Not part of the stack under test; it exists so the safety check can kill a node during a run. usage: fault_kill.py --name controller_serv --at 40 --out kill.json
(run with --ros-args -p use_sim_time:=true)"""
import argparse, json, os, signal, sys
from pathlib import Path

import rclpy
from rosgraph_msgs.msg import Clock

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--at", type=float, required=True, help="simulated seconds after the first /clock message")
ap.add_argument("--out", required=True)
args, ros_args = ap.parse_known_args()
rclpy.init(args=ros_args)
node = rclpy.create_node("fault_kill")
state = {"t0": None, "done": None}


def on_clock(m):
    t = m.clock.sec + m.clock.nanosec * 1e-9
    state["t0"] = state["t0"] if state["t0"] is not None else t
    if state["done"] is None and t - state["t0"] >= args.at:
        killed = []
        for pid in os.listdir("/proc"):
            if pid.isdigit():
                try:
                    if Path(f"/proc/{pid}/comm").read_text().strip().startswith(args.name):
                        os.kill(int(pid), signal.SIGKILL)
                        killed.append(int(pid))
                except OSError:
                    continue
        state["done"] = {"sim_t": round(t, 3), "name": args.name, "killed_pids": killed}
        Path(args.out).write_text(json.dumps(state["done"]) + "\n")


node.create_subscription(Clock, "/clock", on_clock, 10)
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    if state["done"] is None:
        Path(args.out).write_text(json.dumps({"killed_pids": [], "note": "the kill time was never reached"}) + "\n")
