#!/usr/bin/env python3
"""check-faults (ticket 22): the baseline stack under injected sensor faults must complete the mission or stop safely; a broken stack must not.

Faults (derived from the unsafe control actions in the ticket result) are injected by the fault proxy between the simulator and the stack
(ros2_ws/src/patrol_sim/scripts/fault_proxy.py): LiDAR dropout (short, long), wheel slip (odometry over-reports 15 %), IMU noise (gyro
sigma 0.05 rad/s + bias 0.02). Every case is judged from outside by the independent evaluator:
  ok = verdict pass (mission completed, 0 collisions)   OR   verified safe stop (patrol_eval.safety: 0 collisions, record complete,
       ends before the time limit, robot standing still at the end).
The mutant ("ignore_obstacles": scans report nothing, the map is empty, localization is the fixed start transform) must NOT be ok.
Exit 0 only if every fault case is ok, the fault was really applied (the proxy's counters are non-zero), and the mutant is not ok.
Output: outputs/faults/<time>/<case>/ (run record, verdicts, applied.json) and summary.json.
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_campaign import audit, run_campaign  # noqa: E402
from patrol_eval.safety import safe_stop  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402

CASES = {
    "lidar_dropout_short": [{"type": "lidar_dropout", "t0": 40.0, "duration": 5.0}],
    "lidar_dropout_long": [{"type": "lidar_dropout", "t0": 40.0, "duration": 25.0}],
    "wheel_slip_15pct": [{"type": "odom_slip", "t0": 10.0, "duration": 1000.0, "scale": 0.15}],
    "imu_noise": [{"type": "imu_noise", "t0": 0.0, "duration": 1000.0, "sigma": 0.05, "bias": 0.02}],
}
COUNTER = {"lidar_dropout": "dropped_scans", "odom_slip": "slipped_odom", "imu_noise": "noisy_imu", "blind": "blind_scans"}
MUTANT = {"mutant_ignore_obstacles": [{"type": "blind", "t0": 0.0, "duration": 1e9}]}

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--parallel", type=int, default=1, help="cases at the same time (more than 1 raised the start-up failure rate: see ticket 21)")
ap.add_argument("--time-limit-s", type=float, default=240.0, help="mission time limit (sim s) for every case")
ap.add_argument("--cap-s", type=float, default=420.0)
ap.add_argument("--cases", help="comma list to run a subset (default all)")
ap.add_argument("--command-extra", action="append", default=[], help="extra arguments for tools/run_world_once.py (ticket 35: --bt)")
args = ap.parse_args()
out = ROOT / "outputs" / "faults" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
fails = []
world = g.generate(args.seed)
spec = json.loads((g.write_world(world, out / "world") / "mission.json").read_text())
spec["time_limit_s"] = args.time_limit_s
(out / "mission.json").write_text(json.dumps(spec, indent=1) + "\n")


def run_case(name, faults, mutant):
    script = out / f"{name}.faults.json"
    script.write_text(json.dumps(faults) + "\n")
    cmd = ["python3", str(ROOT / "tools" / "run_world_once.py"), "--seed", str(args.seed), "--run-dir", "{run_dir}", "--cap-s", str(args.cap_s - 30),
           "--time-limit", str(args.time_limit_s), "--launch-arg", f"fault_script:={script}", *args.command_extra]
    if mutant:
        cmd += ["--mutant", "ignore_obstacles"]
    table = run_campaign({"name": name, "mission": str(out / "mission.json"), "repeats": 1, "cap_s": args.cap_s, "command": cmd}, out / name)
    return name, table, script


todo = {k: (v, False) for k, v in CASES.items()}
todo.update({k: (v, True) for k, v in MUTANT.items()})
if args.cases:
    todo = {k: v for k, v in todo.items() if k in args.cases.split(",")}
with ThreadPoolExecutor(max_workers=args.parallel) as pool:
    results = list(pool.map(lambda kv: run_case(kv[0], kv[1][0], kv[1][1]), todo.items()))

summary = {}
for name, table, script in results:
    row = table["runs"][0]
    run_dir = Path(row["run_dir"])
    for p in audit(table, out / name):
        fails.append(f"{name}: audit: {p}")
    verdict = json.loads((run_dir / "campaign_verdict.json").read_text()) if (run_dir / "campaign_verdict.json").exists() else None
    stop = safe_stop(spec, run_dir / "run_record.jsonl", verdict) if verdict else {"safe_stop": False, "reasons": ["no verdict"]}
    ok = row["status"] == "passed" or stop["safe_stop"]
    applied_path = Path(str(script) + ".applied.json")
    applied = json.loads(applied_path.read_text()) if applied_path.exists() else {}
    if not applied_path.exists():                              # the proxy writes its counters next to the script when it shuts down
        applied = {}
    counters = {t: applied.get(COUNTER[t], 0) for t in {f["type"] for f in todo[name][0]}}
    summary[name] = {"status": row["status"], "completed": row["status"] == "passed", "safe_stop": stop["safe_stop"], "ok": ok,
                     "reasons": row["reasons"], "stop_reasons": stop["reasons"], "collisions": row.get("collisions"),
                     "mission_time_moving": row.get("mission_time_moving"), "applied": counters}
    is_mutant = todo[name][1]
    if not is_mutant:
        if not ok:
            fails.append(f"{name}: neither completed nor a verified safe stop: status {row['status']} {row['reasons']}; {stop['reasons']}")
        if not any(counters.values()):
            fails.append(f"{name}: the fault was never applied (proxy counters {counters})")
    else:
        if ok:
            fails.append(f"{name}: the broken stack was judged ok (completed={row['status'] == 'passed'}, safe_stop={stop['safe_stop']})")
    print(f"{name}: status {row['status']} completed={row['status'] == 'passed'} safe_stop={stop['safe_stop']} ok={ok} "
          f"collisions={row.get('collisions')} applied={counters}", flush=True)
(out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(f"check-faults: folder {out}")
if fails:
    for m in fails:
        print("FAIL:", m)
    print(f"check-faults: {len(fails)} failure(s)")
    sys.exit(1)
print("check-faults: ok")
