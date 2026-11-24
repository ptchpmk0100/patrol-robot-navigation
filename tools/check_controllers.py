#!/usr/bin/env python3
"""check-controllers (ticket 38): the rotation shim + regulated pure pursuit baseline against MPPI and DWB on identical worlds and seeds.

Each controller is one stack configuration (an override file passed as nav_params:=; the baseline is no override) run through tools/benchmark_dev.py
on the same generated worlds (door chokepoints of 1.1 m or more; the phase 2 worlds have no ramps, so ramps wait for the phase 3 campus) with the
same repeats. The decision rule is fixed HERE, before any run:
  MPPI replaces the baseline controller only if ALL hold (otherwise the rotation shim + regulated pure pursuit stays):
    (a) real time: the median over worlds of the controller process CPU per 20 Hz cycle is at most 25 ms (half of the 50 ms period, leaving room for the rest);
    (b) it does not lose: worlds where every repeat passed, and the run pass rate, are at least the baseline's, and it has no collision;
    (c) speed: the median over worlds of its mission time is at most 1.2 times the baseline's (the phase 2 limit).
DWB is reported, never chosen (it is only the third reference).
Exit nonzero if any controller has fewer runs than planned (a missing result), any run collided without being counted, or a campaign audit failed.
Output: outputs/controllers/<time>/<controller>/ (benchmark folders), decision.json; the decision is stored in benchmarks/controller_decision.json.
"""
import argparse, json, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = {"rpp_shim": None, "mppi": "ros2_ws/src/patrol_sim/config/controller_mppi.yaml", "dwb": "ros2_ws/src/patrol_sim/config/controller_dwb.yaml"}
MAX_CPU_MS = 25.0
MAX_TIME_RATIO = 1.2

ap = argparse.ArgumentParser()
ap.add_argument("--worlds", type=int, default=8)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--seed-start", type=int, default=100)
ap.add_argument("--parallel", type=int, default=2)
ap.add_argument("--controllers", default="rpp_shim,mppi,dwb")
ap.add_argument("--out", default="")
args = ap.parse_args()
out = Path(args.out) if args.out else ROOT / "outputs" / "controllers" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True, exist_ok=True)
fails, tables = [], {}
for name in args.controllers.split(","):
    folder = out / name
    if not (folder / "table.json").exists():
        cmd = ["python3", str(ROOT / "tools" / "benchmark_dev.py"), "--smoke", "--worlds", str(args.worlds), "--repeats", str(args.repeats),
               "--seed-start", str(args.seed_start), "--parallel", str(args.parallel), "--out", str(folder)]
        if CONFIGS[name]:
            cmd += ["--command-extra=--launch-arg", f"--command-extra=nav_params:={ROOT / CONFIGS[name]}"]
        print(f"{name}: running {args.worlds} worlds x {args.repeats} repeats ...", flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            fails.append(f"{name}: benchmark_dev exited {r.returncode}")
    if not (folder / "table.json").exists():
        fails.append(f"{name}: no table (missing result)")
        continue
    t = json.loads((folder / "table.json").read_text())
    tables[name] = t
    if t["total"]["runs"] != args.worlds * args.repeats:
        fails.append(f"{name}: {t['total']['runs']} runs in the table, {args.worlds * args.repeats} planned")


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


rows = {}
for name, t in tables.items():
    w = t["worlds"]
    rows[name] = {"runs": t["total"]["runs"], "run_pass_rate": t["total"]["run_pass_rate"], "worlds_all_pass": t["total"]["worlds_passed"],
                  "collisions": t["total"]["collisions_total"], "failed_starts": t["total"]["failed_starts"], "aborted": t["total"]["aborted"],
                  "controller_ms_per_cycle": med([x["controller_ms_per_cycle"] for x in w]),
                  "mission_time_median": med([x["mission_time_moving_median"] for x in w]),
                  "clearance_worst": min([x["min_clearance_worst"] for x in w if x["min_clearance_worst"] is not None], default=None)}
decision = {"rule": {"max_cpu_ms_per_cycle": MAX_CPU_MS, "max_time_ratio": MAX_TIME_RATIO}, "rows": rows, "baseline_controller": "rpp_shim", "reasons": []}
if "rpp_shim" in rows and "mppi" in rows:
    b, m = rows["rpp_shim"], rows["mppi"]
    ratio = m["mission_time_median"] / b["mission_time_median"] if m["mission_time_median"] and b["mission_time_median"] else None
    decision["mppi_time_ratio"] = ratio
    checks = [("real time", m["controller_ms_per_cycle"] is not None and m["controller_ms_per_cycle"] <= MAX_CPU_MS,
               f"CPU per cycle {m['controller_ms_per_cycle']} ms against the {MAX_CPU_MS} ms limit"),
              ("does not lose", m["worlds_all_pass"] >= b["worlds_all_pass"] and m["run_pass_rate"] >= b["run_pass_rate"] and m["collisions"] == 0,
               f"all-pass worlds {m['worlds_all_pass']} against {b['worlds_all_pass']}, pass rate {m['run_pass_rate']:.3f} against {b['run_pass_rate']:.3f}, collisions {m['collisions']}"),
              ("speed", ratio is not None and ratio <= MAX_TIME_RATIO, f"mission time ratio {ratio} against {MAX_TIME_RATIO}")]
    for label, ok, why in checks:
        decision["reasons"].append(f"{label}: {'ok' if ok else 'NOT met'} ({why})")
    if all(ok for _, ok, _ in checks):
        decision["baseline_controller"] = "mppi"
(out / "decision.json").write_text(json.dumps(decision, indent=1) + "\n")
print(f"{'controller':10} {'runs':>5} {'pass':>6} {'worlds ok':>9} {'coll':>5} {'CPU ms/cycle':>13} {'median s':>9}")
for n, r in rows.items():
    f = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"          # noqa: E731
    print(f"{n:10} {r['runs']:5d} {r['run_pass_rate']:6.3f} {r['worlds_all_pass']:9d} {r['collisions']:5d} {f(r['controller_ms_per_cycle'], 2):>13} {f(r['mission_time_median']):>9}")
for line in decision["reasons"]:
    print(line)
print(f"baseline controller after this comparison: {decision['baseline_controller']}")
print(f"check-controllers: folder {out}")
if fails:
    for f_ in fails:
        print("FAIL:", f_)
    print(f"check-controllers: {len(fails)} failure(s)")
    sys.exit(1)
print("check-controllers: ok")
