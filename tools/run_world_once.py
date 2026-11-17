#!/usr/bin/env python3
"""Run the Nav2 baseline (AMCL + wheel-IMU EKF, saved true map) once on a generated world, headless. The stack under test for the
campaign runner and the benchmarks (tickets 21 onwards). Judging is not done here: the campaign runner evaluates run_record.jsonl.

usage: run_world_once.py --seed N --run-dir DIR [--cap-s 420] [--corridor-width W --clutter D --moving K]
Writes into DIR: the world files (gen_s<N>/), run_record.jsonl, stack_log.json, estimate.jsonl, launch.log, cpu.json (CPU seconds per
stack process and the sim seconds of the mission). Exit 0 if the stack reports a finished mission without missed waypoints.
"""
import argparse, json, os, signal, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_worlds import generated as g  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--run-dir", required=True)
ap.add_argument("--cap-s", type=float, default=420.0)
ap.add_argument("--corridor-width", type=float, default=g.DEFAULTS["corridor_width"])
ap.add_argument("--clutter", type=float, default=g.DEFAULTS["clutter_density"])
ap.add_argument("--moving", type=int, default=g.DEFAULTS["moving"])
ap.add_argument("--mode", default="amcl")
ap.add_argument("--launch-arg", action="append", default=[], help="extra launch argument NAME:=VALUE (e.g. fault_script:=...)")
args = ap.parse_args()
run_dir = Path(args.run_dir).resolve()
world = g.generate(args.seed, args.corridor_width, args.clutter, args.moving)
d = g.write_world(world, run_dir)
spec = json.loads((d / "mission.json").read_text())
sx, sy = spec["start_pose"][:2]
start = {**spec, "start_pose": [0.0, 0.0, 0.0], "dock": {**spec["dock"], "position": [0.0, 0.0]},
         "checkpoints": [{**c, "position": [round(c["position"][0] - sx, 3), round(c["position"][1] - sy, 3)]} for c in spec["checkpoints"]]}
(d / "mission_start_frame.json").write_text(json.dumps(start, indent=1) + "\n")
ymap = (d / "map.yaml").read_text()          # the world's own true map with the origin moved into the robot's start frame
(d / "map_start_frame.yaml").write_text("".join(
    f"origin: [{round(float(l.split('[')[1].split(',')[0]) - sx, 3)}, {round(float(l.split(',')[1]) - sy, 3)}, 0.0]\n" if l.startswith("origin") else l + "\n"
    for l in ymap.splitlines()))
tag = f"{os.getpid()}-{args.seed}"
env = dict(os.environ, GZ_PARTITION=f"w-{tag}", ROS_DOMAIN_ID=str(1 + (os.getpid() * 7 + args.seed) % 200))
log = open(d.parent / "launch.log", "w")
cmd = ["ros2", "launch", "patrol_sim", "patrol_world.launch.py", f"world_dir:={d}", f"run_dir:={run_dir}", f"mode:={args.mode}",
       f"mission:={d / 'mission_start_frame.json'}", f"map_yaml:={d / 'map_start_frame.yaml'}", f"seed:={args.seed}", *args.launch_arg]
launch = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

# CPU time per process of the stack (user + system seconds), sampled from /proc once a second; the last value seen per pid is kept
TICK = os.sysconf("SC_CLK_TCK")
seen, stop = {}, threading.Event()


def sample():
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            raw = Path(f"/proc/{pid}/stat").read_text()
            comm = raw[raw.index("(") + 1:raw.rindex(")")]
            f = raw[raw.rindex(")") + 2:].split()
            if int(f[2]) != launch.pid:                      # field 5 (pgrp) of the stat line; the launch is its own process group
                continue
            seen[int(pid)] = (comm, (int(f[11]) + int(f[12])) / TICK)
        except (OSError, ValueError, IndexError):
            continue


def sampler():
    while not stop.is_set():
        sample()
        stop.wait(1.0)


threading.Thread(target=sampler, daemon=True).start()
t0 = time.time()
while launch.poll() is None and time.time() - t0 < args.cap_s:
    time.sleep(0.5)
capped = launch.poll() is None
if capped:
    for sig, wait in ((signal.SIGINT, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(launch.pid, sig)
            launch.wait(timeout=wait)
            break
        except (subprocess.TimeoutExpired, ProcessLookupError):
            continue
try:
    os.killpg(launch.pid, signal.SIGKILL)
except ProcessLookupError:
    pass
stop.set()
cpu = {}
for comm, secs in seen.values():
    cpu[comm] = round(cpu.get(comm, 0.0) + secs, 2)
sl = run_dir / "stack_log.json"
stack = json.loads(sl.read_text()) if sl.exists() else {}
start_t, end_t = stack.get("mission_start_sim_t"), stack.get("mission_end_sim_t")
(run_dir / "cpu.json").write_text(json.dumps({"cpu_s": cpu, "mission_sim_s": None if start_t is None or end_t is None else end_t - start_t,
                                              "wall_s": round(time.time() - t0, 1), "controller_hz": 20.0, "planner_hz": 1.0}) + "\n")
ok = stack.get("result") == "TaskResult.SUCCEEDED" and stack.get("missed_waypoints") == [] and not capped
print(f"run_world_once seed {args.seed}: result {stack.get('result')} missed {stack.get('missed_waypoints')} capped {capped}")
sys.exit(0 if ok else 1)
