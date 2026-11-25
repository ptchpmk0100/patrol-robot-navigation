#!/usr/bin/env python3
"""check-dynamic (ticket 23): the baseline stack with moving obstacles and with a corridor blocked after the mission starts.

Two scenario types on 10 seeds x 5 repeats each (200 to 209; 100 runs):
  movers: two people/carts walk back and forth along the corridor (generator parameter moving=2), driven through Gazebo's set_pose;
  block:  a blocker appears across the corridor 25 s into the mission (never on top of the robot). The evaluator decides which
          checkpoints became unreachable (no collision-free path from the robot's place); those are reported as skipped "unreachable".
Exit 0 only if no run had a collision, no run hung (ended by the wall cap, aborted, or reached the mission time limit), every campaign
passes the audit and every planned run is in the table. Completion is reported, not required: a blocked corridor may leave checkpoints
unreachable, and the result says so honestly.
Output: outputs/dynamic/<time>/ (campaign folders, table.json, table.md); --store-baseline also writes benchmarks/dynamic_baseline.json.
"""
import argparse, json, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_campaign import audit, run_campaign  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402
from patrol_worlds.scenarios import apply_scenario  # noqa: E402

MIN_MOVER_TRAVEL_M = 3.0      # each mover walks at least this far in a run, else the scenario did not happen
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--seed-start", type=int, default=200)
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--parallel", type=int, default=2, help="simulators at the same time; 3 gave 9 start-up failures in 100 runs, 2 gave 1 in 200 (tickets 21, 23)")
ap.add_argument("--time-limit-s", type=float, default=300.0, help="mission time limit (sim s)")
ap.add_argument("--cap-s", type=float, default=480.0)
ap.add_argument("--scenarios", default="movers,block")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--command-extra", action="append", default=[], help="extra arguments for tools/run_world_once.py (ticket 35: --bt); never stored as the baseline")
ap.add_argument("--store-baseline", action="store_true")
args = ap.parse_args()
if args.store_baseline and args.command_extra:
    sys.exit("check-dynamic: the stored baseline is the baseline stack; drop --command-extra")
if args.store_baseline and args.smoke:
    sys.exit("check-dynamic: --smoke results are never stored as the baseline")
if not args.smoke and (args.seeds < 10 or args.repeats < 5):
    sys.exit("check-dynamic: the ticket asks for at least 10 seeds x 5 repeats (use --smoke for a quick test)")
out = ROOT / "outputs" / "dynamic" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
fails = []
jobs = []
for kind in args.scenarios.split(","):
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        world = g.generate(seed, moving=2 if kind == "movers" else 0)
        scenario = ({"kind": "movers"} if kind == "movers" else
                    {"kind": "block", "t": 25.0, "x": 0.0, "size": [0.4, round(world["corridor_width"] + 0.1, 2)], "min_robot_distance": 2.5})
        name = f"{kind}_s{seed}"
        d = g.write_world(world, out / "worlds" / name)
        m = json.loads((d / "mission.json").read_text())
        m["time_limit_s"] = args.time_limit_s
        (d / "mission.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
        apply_scenario(d, scenario)
        sfile = out / "worlds" / f"{name}.scenario.json"
        sfile.write_text(json.dumps(scenario) + "\n")
        cmd = ["python3", str(ROOT / "tools" / "run_world_once.py"), "--seed", str(seed), "--run-dir", "{run_dir}", "--cap-s", str(args.cap_s - 30),
               "--time-limit", str(args.time_limit_s), "--scenario", str(sfile), "--moving", "2" if kind == "movers" else "0", *args.command_extra]
        jobs.append((kind, seed, {"name": name, "mission": str(d / "mission.json"), "repeats": args.repeats, "cap_s": args.cap_s, "command": cmd}))


def run(job):
    kind, seed, spec = job
    return kind, seed, run_campaign(spec, out / spec["name"])


t0 = time.time()
with ThreadPoolExecutor(max_workers=args.parallel) as pool:
    results = list(pool.map(run, jobs))
wall = time.time() - t0

med = lambda xs: statistics.median(xs) if xs else None          # noqa: E731
summary = {}
for kind in args.scenarios.split(","):
    rows, per_world = [], []
    for k, seed, table in (r for r in results if r[0] == kind):
        name = f"{kind}_s{seed}"
        for p in audit(table, out / name):
            fails.append(f"{name}: audit: {p}")
        if len(table["runs"]) != args.repeats:
            fails.append(f"{name}: {len(table['runs'])} rows for {args.repeats} repeats")
        for r in table["runs"]:
            vpath = Path(r["run_dir"]) / "campaign_verdict.json"
            v = json.loads(vpath.read_text()) if vpath.exists() else {}
            r["unreachable"] = v.get("unreachable", [])
            r["dock_unreachable"] = v.get("dock_unreachable", False)
            rows.append(r)
            if r["status"] != "failed_start":                  # the scenario must really have happened (the movers once stood still in all 50 runs)
                ap_ = Path(r["run_dir"]) / "scenario_applied.json"
                applied = json.loads(ap_.read_text()) if ap_.exists() else None
                if applied is None:
                    fails.append(f"{name} run {r['index']}: no scenario_applied.json (the scenario driver wrote nothing)")
                elif kind == "movers":
                    walked = applied.get("moved_m", {})
                    if len(walked) < 2 or min(walked.values()) < MIN_MOVER_TRAVEL_M:
                        fails.append(f"{name} run {r['index']}: the movers did not walk (moved_m {walked}, at least {MIN_MOVER_TRAVEL_M} m each wanted)")
                elif kind == "block" and "blocker" not in applied.get("placed", {}):
                    fails.append(f"{name} run {r['index']}: the blocker was never placed")
            if (r.get("collisions") or 0) > 0:
                fails.append(f"{name} run {r['index']}: {r['collisions']} collision(s) with {v.get('collided_with')}")
            if r["status"] == "aborted" or r["capped"] or "time_limit" in r["reasons"]:
                fails.append(f"{name} run {r['index']}: hang (status {r['status']}, reasons {r['reasons']})")
        per_world.append({"seed": seed, "passed": table["summary"]["passed"], "failed_start": table["summary"]["failed_start"],
                          "aborted": table["summary"]["aborted"]})
    ok = [r for r in rows if r["status"] == "passed"]
    summary[kind] = {"runs": len(rows), "completed": len(ok), "failed_start": sum(r["status"] == "failed_start" for r in rows),
                     "aborted": sum(r["status"] == "aborted" for r in rows), "failed": sum(r["status"] == "failed" for r in rows),
                     "collisions_total": sum(r.get("collisions") or 0 for r in rows),
                     "runs_with_unreachable_checkpoints": sum(bool(r["unreachable"]) for r in rows),
                     "runs_with_unreachable_dock": sum(r["dock_unreachable"] for r in rows),
                     "mission_time_moving_median": med([r["mission_time_moving"] for r in ok if r.get("mission_time_moving") is not None]),
                     "mission_time_moving_worst": max([r["mission_time_moving"] for r in ok if r.get("mission_time_moving") is not None], default=None),
                     "min_clearance_worst": min([r["min_clearance"] for r in ok if r.get("min_clearance") is not None], default=None),
                     "per_world": per_world}
table = {"schema": 1, "kind": "dynamic_baseline", "seeds": [args.seed_start, args.seed_start + args.seeds - 1], "repeats": args.repeats,
         "time_limit_s": args.time_limit_s, "wall_s": round(wall), "scenarios": summary}
(out / "table.json").write_text(json.dumps(table, indent=1) + "\n")
f = lambda v, n=1: "-" if v is None else f"{v:.{n}f}"          # noqa: E731
md = ["# Dynamic scenarios: nav2 baseline", "", f"{args.seeds} seeds x {args.repeats} repeats per scenario (wall {round(wall)} s).", "",
      "| scenario | runs | completed | failed start | aborted | failed | collisions | runs with unreachable checkpoints | unreachable dock | median s | worst s |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for k, s in summary.items():
    md.append(f"| {k} | {s['runs']} | {s['completed']} | {s['failed_start']} | {s['aborted']} | {s['failed']} | {s['collisions_total']} | "
              f"{s['runs_with_unreachable_checkpoints']} | {s['runs_with_unreachable_dock']} | {f(s['mission_time_moving_median'])} | {f(s['mission_time_moving_worst'])} |")
(out / "table.md").write_text("\n".join(md) + "\n")
if args.store_baseline and not fails:
    (ROOT / "benchmarks").mkdir(exist_ok=True)
    dst = ROOT / "benchmarks" / "dynamic_baseline.json"
    if dst.exists():
        sys.exit(f"check-dynamic: {dst} exists; refusing to overwrite")
    dst.write_text(json.dumps(table, indent=1) + "\n")
    (ROOT / "benchmarks" / "dynamic_baseline.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
print(f"check-dynamic: folder {out}")
if fails:
    for m in fails[:30]:
        print("FAIL:", m)
    print(f"check-dynamic: {len(fails)} failure(s)")
    sys.exit(1)
print("check-dynamic: ok")
