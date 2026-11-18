#!/usr/bin/env python3
"""Video frame recorder (ticket 25): saves the images of a Gazebo camera sensor as numbered PNG files. Gazebo transport only (like the
ground-truth recorder); never part of the stack under test. ffmpeg turns the frames into a video afterwards.
usage: video_recorder.py --topic /spectator/image --out FRAMES_DIR [--every 1]
"""
import argparse, os, sys, threading, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--topic", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--every", type=int, default=1, help="keep every n-th frame")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=False)

from PIL import Image
from gz.msgs10.image_pb2 import Image as GzImage
from gz.transport13 import Node

state = {"n": 0, "kept": 0, "t_first": None, "t_last": None}
stamps = open(out / "frames.jsonl", "w")          # one line per saved frame: its simulation time (the overlay is drawn from the logs at that time)
lock = threading.Lock()


def on_image(msg):
    with lock:
        state["n"] += 1
        if (state["n"] - 1) % args.every:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        state["t_first"] = state["t_first"] if state["t_first"] is not None else t
        state["t_last"] = t
        Image.frombytes("RGB", (msg.width, msg.height), bytes(msg.data)).save(out / f"frame_{state['kept']:06d}.png", compress_level=1)
        stamps.write(f'{{"i": {state["kept"]}, "t": {t:.4f}}}\n')
        stamps.flush()
        state["kept"] += 1


node = Node()
node.subscribe(GzImage, args.topic, on_image)
try:
    while True:
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    with lock:
        (out / "frames.txt").write_text(f"frames {state['kept']} of {state['n']}; sim time {state['t_first']} to {state['t_last']}\n")
