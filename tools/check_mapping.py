#!/usr/bin/env python3
"""check-mapping (ticket 19): slam_toolbox maps generated worlds while Nav2 drives a scripted visit of every room; the saved map is scored against the true world.

For each fixed seed: generate the world, choose a stop in every room, launch the simulator + slam_toolbox + the Nav2 baseline
(driving over the true map expressed in the robot's start frame) headless, save the SLAM map, then score it with patrol_eval.mapscore (reads only the map files and the mission
spec). Exit 0 only if, for every seed, every room stop was visited, the map files exist, and the overlap is at least the
threshold. The threshold starts at 0.85; it may be raised or revised once after the first run, never lowered afterwards
(recorded in MAP_OVERLAP_THRESHOLD below and in the ticket result).
Output: outputs/mapping/<time>/rep<k>/gen_s<seed>/ (world files, mapping_mission.json, run_record.jsonl, slam_map.pgm, slam_map.yaml,
stack_log.json, score.json, launch.log) and outputs/mapping/<time>/summary.json.
"""
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_eval.mapscore import score_map, seed_verdict  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402
from patrol_worlds.route import room_stops  # noqa: E402

MAP_OVERLAP_THRESHOLD = 0.85

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="1,2,3,4")
ap.add_argument("--repeats", type=int, default=3, help="maps per seed; the overlap that is compared with the threshold is the median of them (SLAM output varies from run to run)")
ap.add_argument("--cap-s", type=float, default=700.0, help="wall-clock cap per seed")
ap.add_argument("--threshold", type=float, default=MAP_OVERLAP_THRESHOLD)
ap.add_argument("--nav-params", default="", help="experiment only: a Nav2 parameter file whose keys override config/nav2_patrol.yaml (recorded in summary.json)")
ap.add_argument("--plan-log", action="store_true", help="also write rep<k>/gen_s<seed>/overlay.jsonl (scans and the global plan, about 10 MB per run) for the controller diagnosis (ticket 49)")
ap.add_argument("--slam-params", default="", help="experiment only: a slam_toolbox parameter file instead of config/slam_patrol.yaml (recorded in summary.json)")
args = ap.parse_args()
if args.threshold < MAP_OVERLAP_THRESHOLD:
    sys.exit(f"check-mapping: the threshold may never be lowered (minimum {MAP_OVERLAP_THRESHOLD})")
out = ROOT / "outputs" / "mapping" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True, exist_ok=False)
fails, summary = [], {}
scores = {}          # seed -> overlaps of its repeats


def fail(msg):
    fails.append(msg)
    print("FAIL:", msg, flush=True)


for seed, rep_i in [(int(s), r) for s in args.seeds.split(",") for r in range(args.repeats)]:
    d = g.write_world(g.generate(seed), out / f"rep{rep_i}")
    spec = json.loads((d / "mission.json").read_text())
    sx, sy = spec["start_pose"][:2]
    stops = room_stops(g.generate(seed))
    # the mapper's frame starts at the robot: the mapping mission and the map Nav2 drives on are in that start frame
    cps = [{"id": f"room{i + 1}", "position": [round(x - sx, 3), round(y - sy, 3)], "radius": 0.5, "inspect_s": 0.0, "optional": False}
           for i, (x, y) in enumerate(stops[:-1])]
    (d / "mapping_mission.json").write_text(json.dumps({"schema": 1, "world": spec["world"], "seed": seed, "start_pose": [0.0, 0.0, 0.0],
                                                        "checkpoints": cps, "dock": {"position": [0.0, 0.0], "radius": 0.5},
                                                        "time_limit_s": 1500.0}, indent=1) + "\n")
    ymap = (d / "map.yaml").read_text()          # the world's own true map, origin shifted into the start frame
    (d / "true_map_start_frame.yaml").write_text("".join(
        f"origin: [{round(float(l.split('[')[1].split(',')[0]) - sx, 3)}, {round(float(l.split(',')[1]) - sy, 3)}, 0.0]\n" if l.startswith("origin") else l + "\n"
        for l in ymap.splitlines()))
    env = dict(os.environ, GZ_PARTITION=f"map-{os.getpid()}-{seed}-{rep_i}", ROS_DOMAIN_ID=str(100 + (os.getpid() + seed + rep_i) % 100))
    log = open(d / "launch.log", "w")
    launch = subprocess.Popen(["ros2", "launch", "patrol_sim", "patrol_world.launch.py", f"world_dir:={d}", f"run_dir:={d}", "mode:=slam",
                               f"mission:={d / 'mapping_mission.json'}", f"map_yaml:={d / 'true_map_start_frame.yaml'}",
                               f"seed:={seed}"] + ([f"slam_params:={Path(args.slam_params).resolve()}"] if args.slam_params else [])
                              + ([f"nav_params:={Path(args.nav_params).resolve()}"] if args.nav_params else [])
                              + ([f"overlay_log:={d / 'overlay.jsonl'}"] if args.plan_log else []), env=env, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=True)
    t0 = time.time()
    while launch.poll() is None and time.time() - t0 < args.cap_s:
        time.sleep(1.0)
    capped = launch.poll() is None
    if launch.poll() is None:
        for sig, wait in ((signal.SIGINT, 40), (signal.SIGKILL, 10)):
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
    wall = time.time() - t0
    row = {"seed": seed, "repeat": rep_i, "wall_s": round(wall, 1), "capped": capped}
    summary[f"{seed}.{rep_i}"] = row
    if capped:
        fail(f"seed {seed} repeat {rep_i}: wall-clock cap of {args.cap_s:.0f} s reached")
    sl = d / "stack_log.json"
    stack_log = json.loads(sl.read_text()) if sl.exists() else {}
    row["mission_result"] = stack_log.get("result")
    row["missed_waypoints"] = stack_log.get("missed_waypoints")
    if stack_log.get("result") != "TaskResult.SUCCEEDED" or stack_log.get("missed_waypoints") != []:
        fail(f"seed {seed} repeat {rep_i}: the mapping drive did not visit every room: result {stack_log.get('result')!r}, "
             f"missed {stack_log.get('missed_waypoints')!r} ({d / 'launch.log'})")
    if not (d / "slam_map.yaml").exists() or not (d / "slam_map.pgm").exists():
        fail(f"seed {seed} repeat {rep_i}: no saved map")
        continue
    score = score_map(spec, d / "slam_map.yaml", map_offset=tuple(spec["start_pose"][:2]))
    (d / "score.json").write_text(json.dumps(score, indent=1) + "\n")
    row.update(score)
    print(f"seed {seed} repeat {rep_i}: overlap {score['overlap']:.3f} (precision {score['precision']:.3f}, recall {score['recall']:.3f}), wall {wall:.0f} s",
          flush=True)
    scores.setdefault(seed, []).append(score["overlap"])
for seed, overlaps in scores.items():
    median, ok = seed_verdict(overlaps, args.threshold)
    print(f"seed {seed}: overlaps {[round(o, 3) for o in overlaps]}, median {median:.3f}, minimum {min(overlaps):.3f}", flush=True)
    if not ok:
        fail(f"seed {seed}: the median map overlap {median:.3f} of {len(overlaps)} maps is below the threshold {args.threshold}")
(out / "summary.json").write_text(json.dumps({"threshold": args.threshold, "repeats": args.repeats, "slam_params": args.slam_params or "config/slam_patrol.yaml", "nav_params": args.nav_params or "config/nav2_patrol.yaml", "overlaps": scores, "runs": summary}, indent=1) + "\n")
print(f"check-mapping: folder {out}")
if fails:
    print(f"check-mapping: {len(fails)} failure(s)")
    sys.exit(1)
print("check-mapping: ok")
