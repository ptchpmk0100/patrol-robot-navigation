#!/usr/bin/env python3
"""check-patrol-fixed (ticket 16): run the Nav2 patrol mission headless in the fixed world and judge it from outside.

Exit 0 only if ALL hold; every failure is printed and the exit status is 1:
  - the run finishes inside the wall-clock cap (the cap is also enforced here; a hung stack is killed and fails),
  - the independent evaluator (patrol_eval, reads only the mission spec and the run record) says pass,
    with 0 collisions, checkpoints cp1, cp2, cp3 visited in that order, and the dock reached,
  - every ROS node of the stack runs on simulated time (use_sim_time read from the live node),
  - the mission clock started only after the bridge, /clock and odometry were up: no non-zero velocity command is in the
    run record before the mission start time written by the mission runner,
  - the run record carries the seed (same as the spec) and the command log (velocity commands with simulation time).
Run folder: outputs/runs/<run id>/ (run_record.jsonl, stack_log.json, verdict.json, launch.log).
"""
import argparse, json, os, signal, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_eval import evaluate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cap-s", type=float, default=360.0, help="wall-clock cap for the whole run")
ap.add_argument("--run-dir", help="use this existing empty folder as the run folder (the campaign runner passes one per run)")
ap.add_argument("--mission", default=str(ROOT / "ros2_ws/src/patrol_sim/missions/patrol_fixed.json"))
args = ap.parse_args()
spec = json.loads(Path(args.mission).read_text())
fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL:", msg, flush=True)


run_id = f"patrol-fixed-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
if args.run_dir:
    run_dir = Path(args.run_dir).resolve()
    if any(f for f in run_dir.iterdir() if f.name != "campaign_run.log"):
        sys.exit(f"check-patrol-fixed: run folder {run_dir} is not empty; refusing to overwrite")
else:
    run_dir = ROOT / "outputs" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
env = dict(os.environ, GZ_PARTITION=run_id, ROS_DOMAIN_ID=str(100 + os.getpid() % 100))
log = open(run_dir / "launch.log", "w")
launch = subprocess.Popen(["ros2", "launch", "patrol_sim", "patrol_fixed.launch.py", f"run_dir:={run_dir}",
                           f"mission:={args.mission}", f"hold_file:={run_dir / 'start.flag'}"],
                          env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def stop_launch():
    if launch.poll() is None:
        os.killpg(launch.pid, signal.SIGINT)
        try:
            launch.wait(timeout=40)
        except subprocess.TimeoutExpired:
            os.killpg(launch.pid, signal.SIGKILL)
            launch.wait(timeout=10)


def ros(*cmd, timeout=20):
    try:
        return subprocess.run(["ros2", *cmd], env=env, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return ""


def read_sim_time(node):
    """True / False as the live node reports it; None if it never answered (3 tries)."""
    for _ in range(3):
        out = ros("param", "get", node, "use_sim_time")
        if "Boolean value is: True" in out:
            return True
        if "Boolean value is: False" in out:
            return False
    return None


# Helper nodes that Nav2's own nodes create internally for action clients: they expose no parameter services.
INTERNAL = ("_rclcpp_node",)
REQUIRED = {"/map_server", "/planner_server", "/controller_server", "/behavior_server", "/bt_navigator", "/waypoint_follower",
            "/velocity_smoother", "/collision_monitor", "/local_costmap/local_costmap", "/global_costmap/global_costmap",
            "/lifecycle_manager_navigation", "/pointcloud_to_laserscan", "/ros_gz_bridge", "/odom_tf", "/map_to_odom",
            "/basic_navigator"}


# 1. wait for the mission to start, read use_sim_time from every live node, then wait for the run to end
import atexit
atexit.register(stop_launch)                      # an interrupted check must not leave a simulator running
t0 = time.time()
sim_time_nodes = None
while launch.poll() is None and time.time() - t0 < args.cap_s:
    if sim_time_nodes is None and (run_dir / "stack_log.json").exists():
        try:
            if "nav2_ready_sim_t" in json.loads((run_dir / "stack_log.json").read_text()):
                names = set()
                for _ in range(10):                  # discovery right after start can be partial: wait for the full set
                    names = {n for n in ros("node", "list").split()}
                    if REQUIRED <= names:
                        break
                    time.sleep(2.0)
                todo = [n for n in sorted(names)
                        if not (n.startswith(("/_ros2cli", "/launch_ros")) or "transform_listener_impl" in n or n.endswith(INTERNAL))]
                with ThreadPoolExecutor(max_workers=8) as pool:      # the robot is idle (held), so the load is harmless
                    sim_time_nodes = dict(zip(todo, pool.map(read_sim_time, todo)))
                (run_dir / "start.flag").write_text("go\n")      # release the mission: the stack was inspected while idle
        except json.JSONDecodeError:
            pass
    time.sleep(1.0)
capped = launch.poll() is None
if capped:
    fail(f"wall-clock cap of {args.cap_s:.0f} s reached; the stack was killed (see {run_dir / 'launch.log'})")
stop_launch()
wall = time.time() - t0

# 2. node clocks
if sim_time_nodes is None:
    fail("Nav2 never became ready, so use_sim_time could not be read")
else:
    missing = REQUIRED - set(sim_time_nodes)
    if missing:
        fail(f"stack nodes not found: {sorted(missing)}")
    for n, ok in sorted(sim_time_nodes.items()):
        if ok is None:
            fail(f"node {n} did not answer the use_sim_time query")
        elif not ok:
            fail(f"node {n} does not use simulated time")

# 3. run record, stack log, evaluator
rec = run_dir / "run_record.jsonl"
slog = {}
if (run_dir / "stack_log.json").exists():
    try:
        slog = json.loads((run_dir / "stack_log.json").read_text())
    except json.JSONDecodeError:
        fail("stack_log.json is not valid JSON")
if slog.get("result") not in (None, "TaskResult.SUCCEEDED"):
    fail(f"the stack reports result {slog['result']!r} ({slog.get('reason', 'no reason given')})")
verdict = None
if not rec.exists():
    fail("no run_record.jsonl")
else:
    verdict = evaluate(spec, str(rec))
    (run_dir / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print(f"verdict: pass={verdict['pass']} reasons={verdict['reasons']} collisions={verdict['collisions']} "
          f"visited={verdict['visited_order']} dock={verdict['dock_reached']} mission_time={verdict['mission_time']}")
    if not verdict["pass"]:
        fail(f"evaluator verdict is fail: {verdict['reasons']}")
    if verdict["collisions"] != 0:
        fail(f"{verdict['collisions']} collision(s): {verdict['collided_with']}")
    if verdict["visited_order"] != [c["id"] for c in spec["checkpoints"]]:
        fail(f"checkpoints visited {verdict['visited_order']}, expected {[c['id'] for c in spec['checkpoints']]}")
    if not verdict["dock_reached"]:
        fail("dock not reached")
    rows = [json.loads(l) for l in rec.read_text().splitlines() if l.strip().startswith("{")]
    head = [r for r in rows if r.get("type") == "header"]
    cmds = [r for r in rows if r.get("type") == "command"]
    if not head or str(head[0].get("seed")) != str(spec["seed"]):
        fail(f"run record header lacks the seed {spec['seed']}: {head[:1]}")
    if not cmds:
        fail("run record has no command log")
    start_t = slog.get("mission_start_sim_t")
    if start_t is None:
        fail("stack_log has no mission_start_sim_t")
    else:
        early = [c for c in cmds if c["t"] < start_t - 1e-6 and (abs(c["linear"]) > 1e-6 or abs(c["angular"]) > 1e-6)]
        if early:
            fail(f"{len(early)} non-zero velocity command(s) before the mission clock started at t={start_t}")
        up = slog.get("odom_first_sim_t")
        if up is None or start_t < up:
            fail(f"mission clock ({start_t}) started before odometry was up ({up})")
        if slog.get("clock_first_sim_t") is None:
            fail("stack_log has no /clock arrival time")
        if slog.get("missed_waypoints") != []:
            fail(f"the stack itself reports missed waypoints: {slog.get('missed_waypoints')}")

print(f"check-patrol-fixed: wall {wall:.0f} s; run folder {run_dir}")
if fails:
    print(f"check-patrol-fixed: {len(fails)} failure(s)")
    sys.exit(1)
print("check-patrol-fixed: ok")
