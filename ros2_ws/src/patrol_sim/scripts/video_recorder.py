#!/usr/bin/env python3
"""Video frame recorder (ticket 25): saves the images of a Gazebo camera sensor as numbered PNG files and logs the simulation time of every
frame (frames.jsonl). Gazebo transport only (like the ground-truth recorder); never part of the stack under test. ffmpeg turns the frames
into a video afterwards.

The transport callback only queues the image; a pool of worker threads encodes and writes the PNGs. A single thread could not keep up
while the machine was busy (the chase camera was 10 s of simulation behind when the launch stopped everything, and its backlog was lost).
On SIGINT or SIGTERM the queue is drained before the process exits.
usage: video_recorder.py --topic /spectator/image --out FRAMES_DIR [--every 1] [--workers 6]
"""
import argparse, queue, signal, threading, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--topic", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--every", type=int, default=1, help="keep every n-th frame")
ap.add_argument("--workers", type=int, default=6)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=False)

from PIL import Image
from gz.msgs10.image_pb2 import Image as GzImage
from gz.transport13 import Node

state = {"n": 0, "kept": 0, "written": 0, "t_first": None, "t_last": None}
lock = threading.Lock()
jobs = queue.Queue()
stamps = open(out / "frames.jsonl", "w")          # one line per saved frame: its simulation time (the overlay is drawn from the logs at that time)


def worker():
    while True:
        job = jobs.get()
        if job is None:
            jobs.task_done()
            return
        i, t, w, h, data = job
        Image.frombytes("RGB", (w, h), data).save(out / f"frame_{i:06d}.png", compress_level=1)
        with lock:
            stamps.write(f'{{"i": {i}, "t": {t:.4f}}}\n')
            state["written"] += 1
        jobs.task_done()


def on_image(msg):
    with lock:
        state["n"] += 1
        if (state["n"] - 1) % args.every:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        state["t_first"] = state["t_first"] if state["t_first"] is not None else t
        state["t_last"] = t
        i = state["kept"]
        state["kept"] += 1
    jobs.put((i, t, msg.width, msg.height, bytes(msg.data)))


def stop(*_):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, stop)
threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
for th in threads:
    th.start()
node = Node()
node.subscribe(GzImage, args.topic, on_image)
try:
    while True:
        time.sleep(0.5)
except KeyboardInterrupt:
    pass
finally:
    backlog = jobs.qsize()
    for _ in threads:
        jobs.put(None)
    for th in threads:
        th.join()                                  # drain: every queued frame is written before the process ends
    with lock:
        stamps.flush()
        (out / "frames.txt").write_text(f"frames {state['written']} of {state['n']} received ({state['kept']} kept, backlog at stop {backlog}); "
                                        f"sim time {state['t_first']} to {state['t_last']}\n")
