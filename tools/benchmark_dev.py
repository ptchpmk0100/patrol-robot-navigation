#!/usr/bin/env python3
"""check-benchmark-dev (ticket 21): the baseline stack on >= 20 generated worlds x >= 5 repeats; one table.

Worlds are generated from seeds 100.. (the check seeds 1 to 3 of tickets 19 and 20 are not part of the development set). Each world is
a campaign (src/patrol_campaign): every repeat is a row, a failed start or an aborted run counts as a failed run and is never dropped.
A stack passes a world only if every repeat passes. Several worlds run at the same time (--parallel); each uses its own Gazebo
partition and ROS domain.
Exit 0 only if every campaign passes the audit, every planned run is in a table, the numbers of worlds and repeats are at least the
ticket's minimum (20 and 5; --smoke lowers them for a quick test and is refused with --store-baseline).
Output: outputs/benchmarks/dev-<time>/ (per world folder, table.json, table.md); --store-baseline also writes benchmarks/dev_baseline.json/.md.
"""
import argparse, json, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_campaign import audit, run_campaign  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402

MIN_WORLDS, MIN_REPEATS = 20, 5
ap = argparse.ArgumentParser()
ap.add_argument("--min-worlds", type=int, default=MIN_WORLDS, help="the minimum number of worlds this table must have (the sealed set of ticket 39 has fewer than the development set)")
ap.add_argument("--worlds", type=int, default=MIN_WORLDS)
ap.add_argument("--repeats", type=int, default=MIN_REPEATS)
ap.add_argument("--seed-start", type=int, default=100)
ap.add_argument("--parallel", type=int, default=2, help="simulators at the same time; 3 gave 9 start-up failures in 100 runs, 2 gave 1 in 200 (tickets 21, 23)")
ap.add_argument("--cap-s", type=float, default=420.0, help="wall-clock cap per run")
ap.add_argument("--seed-list", help="comma list of world seeds instead of --worlds consecutive seeds from --seed-start (the sealed set of ticket 39)")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--store-baseline", action="store_true")
ap.add_argument("--out", help="output folder (default outputs/benchmarks/dev-<time>)")
ap.add_argument("--command-extra", action="append", default=[], help="extra arguments for tools/run_world_once.py")
args = ap.parse_args()
if args.store_baseline and args.smoke:
    sys.exit("benchmark-dev: --smoke results are never stored as the baseline")
out = Path(args.out) if args.out else ROOT / "outputs" / "benchmarks" / f"dev-{time.strftime('%Y%m%d-%H%M%S')}"
out.mkdir(parents=True, exist_ok=False)
fails = []
seeds = [int(x) for x in args.seed_list.split(",")] if args.seed_list else list(range(args.seed_start, args.seed_start + args.worlds))
if args.seed_list:
    args.worlds = len(seeds)
if not args.smoke and (args.worlds < args.min_worlds or args.repeats < MIN_REPEATS):
    fails.append(f"{args.worlds} worlds x {args.repeats} repeats is below the minimum {args.min_worlds} x {MIN_REPEATS}")
for s in seeds:                                     # world spec for the evaluator, written once per seed before any run
    g.write_world(g.generate(s), out / "worlds")


def one(seed):
    spec = {"name": f"gen_s{seed}", "mission": str(out / "worlds" / f"gen_s{seed}" / "mission.json"), "repeats": args.repeats,
            "cap_s": args.cap_s, "command": ["python3", str(ROOT / "tools" / "run_world_once.py"), "--seed", str(seed), "--run-dir", "{run_dir}",
                                              "--cap-s", str(args.cap_s - 30), *args.command_extra]}
    return seed, run_campaign(spec, out / f"gen_s{seed}")


t0 = time.time()
with ThreadPoolExecutor(max_workers=args.parallel) as pool:
    results = dict(pool.map(one, seeds))
wall = time.time() - t0


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


worlds = []
for s in seeds:
    t = results[s]
    for p in audit(t, out / f"gen_s{s}"):
        fails.append(f"world {s}: audit: {p}")
    if len(t["runs"]) != args.repeats:
        fails.append(f"world {s}: {len(t['runs'])} rows for {args.repeats} repeats")
    su, runs = t["summary"], t["runs"]
    ok = [r for r in runs if r["status"] == "passed"]
    cpu = [r["cpu"] for r in runs if r.get("cpu") and r["cpu"].get("mission_sim_s")]
    # /proc truncates process names to 15 characters ("controller_serv"), so match by prefix
    by = lambda r, name: sum(v for k, v in r["cpu_s"].items() if name.startswith(k) or k.startswith(name))                  # noqa: E731
    ms = lambda name, hz_key: med([1000 * by(r, name) / (r["mission_sim_s"] * r[hz_key]) for r in cpu])                      # noqa: E731
    worlds.append({"seed": s, "passed": su["passed"], "failed": su["failed"], "failed_start": su["failed_start"], "aborted": su["aborted"],
                   "pass_rate": su["pass_rate"], "scenario_pass": su["scenario_pass"],
                   "mission_time_moving_median": su["mission_time_moving"]["median"] if su["mission_time_moving"] else None,
                   "mission_time_moving_worst": su["mission_time_moving"]["worst"] if su["mission_time_moving"] else None,
                   "min_clearance_worst": su["min_clearance"]["min"] if su["min_clearance"] else None,
                   "idle_fraction_median": su["idle_fraction"]["median"] if su["idle_fraction"] else None,
                   "path_ratio_median": su["path_ratio"]["median"] if su["path_ratio"] else None,
                   "collisions_total": su["collisions_total"],
                   "controller_ms_per_cycle": ms("controller_server", "controller_hz"), "planner_ms_per_cycle": ms("planner_server", "planner_hz"),
                   "amcl_ms_per_scan": med([1000 * by(r, "amcl") / (r["mission_sim_s"] * 10.0) for r in cpu])})
allrows = [r for s in seeds for r in results[s]["runs"]]
done = [w for w in worlds if w["pass_rate"] is not None]
total = {"worlds": len(worlds), "repeats": args.repeats, "runs": len(allrows),
         "passed_runs": sum(r["status"] == "passed" for r in allrows),
         "failed_starts": sum(r["status"] == "failed_start" for r in allrows), "aborted": sum(r["status"] == "aborted" for r in allrows),
         "failed": sum(r["status"] == "failed" for r in allrows), "worlds_passed": sum(w["scenario_pass"] for w in worlds),
         "run_pass_rate": sum(r["status"] == "passed" for r in allrows) / len(allrows) if allrows else 0.0,
         "mission_time_moving_median": med([w["mission_time_moving_median"] for w in worlds]),
         "mission_time_moving_worst": max([w["mission_time_moving_worst"] for w in worlds if w["mission_time_moving_worst"] is not None], default=None),
         "min_clearance_worst": min([w["min_clearance_worst"] for w in worlds if w["min_clearance_worst"] is not None], default=None),
         "idle_fraction_median": med([w["idle_fraction_median"] for w in worlds]), "path_ratio_median": med([w["path_ratio_median"] for w in worlds]),
         "collisions_total": sum(w["collisions_total"] for w in worlds), "controller_ms_per_cycle_median": med([w["controller_ms_per_cycle"] for w in worlds]),
         "planner_ms_per_cycle_median": med([w["planner_ms_per_cycle"] for w in worlds]), "amcl_ms_per_scan_median": med([w["amcl_ms_per_scan"] for w in worlds]),
         "wall_s": round(wall), "parallel": args.parallel, "seeds": [seeds[0], seeds[-1]], "seed_list": seeds}
if total["runs"] != args.worlds * args.repeats:
    fails.append(f"{total['runs']} runs in the table, {args.worlds * args.repeats} planned")
table = {"schema": 1, "kind": "dev_benchmark_baseline", "stack": "nav2_baseline (AMCL + EKF, true saved map)", "total": total, "worlds": worlds}
(out / "table.json").write_text(json.dumps(table, indent=1) + "\n")
f = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"          # noqa: E731
md = [f"# Development benchmark: nav2 baseline", "",
      f"{total['worlds']} worlds x {total['repeats']} repeats = {total['runs']} runs (wall {total['wall_s']} s, {total['parallel']} in parallel). "
      f"Run pass rate {total['run_pass_rate']:.3f}; worlds where every repeat passed: {total['worlds_passed']} of {total['worlds']}; "
      f"failed starts {total['failed_starts']}, aborted {total['aborted']}, failed {total['failed']}, collisions {total['collisions_total']}.", "",
      f"Median mission time from first motion {f(total['mission_time_moving_median'], 1)} s, worst run {f(total['mission_time_moving_worst'], 1)} s; worst clearance "
      f"{f(total['min_clearance_worst'], 3)} m; median idle fraction {f(total['idle_fraction_median'], 3)}; median path ratio {f(total['path_ratio_median'], 3)}. "
      f"CPU per cycle (median over worlds): controller {f(total['controller_ms_per_cycle_median'], 2)} ms at 20 Hz, planner {f(total['planner_ms_per_cycle_median'], 1)} ms at "
      f"about 1 Hz (BT replanning), AMCL {f(total['amcl_ms_per_scan_median'], 2)} ms per scan at 10 Hz; whole-process CPU time divided by the configured rates.", "",
      "| seed | passed | failed start | aborted | failed | median s | worst s | worst clearance m | idle | path ratio | collisions |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for w in worlds:
    md.append(f"| {w['seed']} | {w['passed']}/{args.repeats} | {w['failed_start']} | {w['aborted']} | {w['failed']} | {f(w['mission_time_moving_median'], 1)} | "
              f"{f(w['mission_time_moving_worst'], 1)} | {f(w['min_clearance_worst'], 3)} | {f(w['idle_fraction_median'], 3)} | {f(w['path_ratio_median'], 3)} | {w['collisions_total']} |")
(out / "table.md").write_text("\n".join(md) + "\n")
if args.store_baseline and not fails:
    (ROOT / "benchmarks").mkdir(exist_ok=True)
    dst = ROOT / "benchmarks" / "dev_baseline.json"
    if dst.exists():
        sys.exit(f"benchmark-dev: {dst} exists; refusing to overwrite the baseline")
    dst.write_text(json.dumps(table, indent=1) + "\n")
    (ROOT / "benchmarks" / "dev_baseline.md").write_text("\n".join(md) + "\n")
print("\n".join(md[:8]))
print(f"check-benchmark-dev: folder {out}")
if fails:
    for m in fails:
        print("FAIL:", m)
    print(f"check-benchmark-dev: {len(fails)} failure(s)")
    sys.exit(1)
print("check-benchmark-dev: ok")
