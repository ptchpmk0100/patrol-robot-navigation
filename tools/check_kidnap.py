#!/usr/bin/env python3
"""check-kidnap (ticket 36): the robot is carried to another place during the patrol; it must find its pose again and finish or stop safely.

10 kidnap events over 5 seeds (300 to 304, two events per run at mission times 60 s and 150 s): the scenario driver teleports the robot (Gazebo set_pose) to
a free pose at least 4 m from where it is; wheel odometry and IMU know nothing about it. Stack under test: baseline + patrol tree (ticket 35) + AMCL with
augmented recovery + the localization monitor (global localization request, turning in place), launched with the arguments in STACK below.
Stated BEFORE any run:
  - an event counts as recovered when the AMCL estimate is within 0.5 m of the true position for 2 s in a row, within RECOVERY_LIMIT_S = 90 s of the kidnap;
  - the kidnap must have mattered: right after it the estimate is more than 1.0 m off (else the event did not test anything);
  - each run must complete the mission (verdict pass) or end in a verified safe stop (patrol_eval.safety), with 0 collisions.
The mutant (same events, localization monitor off, AMCL recovery off) must NOT be ok: it has to stay lost, or the check cannot see a missing recovery.
Judged from the ground-truth record and the stack's AMCL estimate log only. Exit 0 only if every event of the real stack is recovered, every run is ok
and the mutant is not. Output: outputs/kidnap/<time>/ (campaign folders, summary.json).
"""
import argparse, json, math, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_campaign import audit, run_campaign  # noqa: E402
from patrol_eval.localization import read_estimates, read_truth  # noqa: E402
from patrol_eval.safety import safe_stop  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402
from patrol_worlds.route import room_stops  # noqa: E402

TIMES = [60.0, 150.0]
RECOVERY_LIMIT_S = 90.0
RECOVERED_M, RECOVERED_FOR_S, MATTERED_M = 0.5, 2.0, 1.0
AMCL_CFG = ROOT / "ros2_ws/src/patrol_sim/config/amcl_kidnap.yaml"
STACK = ["--bt", "--launch-arg", "localization_monitor:=true", "--launch-arg", f"amcl_params:={AMCL_CFG}"]

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="300,301,302,303,304")
ap.add_argument("--parallel", type=int, default=1)
ap.add_argument("--time-limit-s", type=float, default=420.0)
ap.add_argument("--cap-s", type=float, default=600.0)
ap.add_argument("--no-mutant", action="store_true")
args = ap.parse_args()
out = ROOT / "outputs" / "kidnap" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
fails = []


def error_series(est, truth, offset):
    """[(t, error m)] of the estimate against the true position (the estimate is in the robot's start frame, the truth in the world frame)."""
    ts = [r[0] for r in truth]
    res, j = [], 0
    for e in est:
        while j + 1 < len(ts) and ts[j + 1] <= e["t"]:
            j += 1
        tr = truth[j]
        res.append((e["t"], math.hypot(e["x"] + offset[0] - tr[1], e["y"] + offset[1] - tr[2])))
    return res


def judge_event(series, t_k):
    """-> (mattered, recovery seconds or None)."""
    after = [(t, e) for t, e in series if t >= t_k]
    if not after:
        return False, None
    just = [e for t, e in after if t_k + 0.5 <= t <= t_k + 3.0]
    mattered = bool(just) and max(just) > MATTERED_M
    run_start = None
    for t, e in after:
        if t > t_k + 1.0 and e < RECOVERED_M:
            run_start = run_start if run_start is not None else t
            if t - run_start >= RECOVERED_FOR_S:
                return mattered, run_start - t_k
        else:
            run_start = None
    return mattered, None


def run_case(seed, mutant):
    name = f"s{seed}" + ("_mutant" if mutant else "")
    world = g.generate(seed)
    d = g.write_world(world, out / name / "world")
    spec = json.loads((d / "mission.json").read_text())
    spec["time_limit_s"] = args.time_limit_s
    (out / name).mkdir(exist_ok=True)
    (out / name / "mission.json").write_text(json.dumps(spec, indent=1) + "\n")
    yaws = [0.0, math.pi / 2, math.pi, -math.pi / 2]
    cands = [[round(x, 3), round(y, 3), yaws[i % 4]] for i, (x, y) in enumerate(room_stops(world))]
    sc = out / f"{name}.scenario.json"
    sc.write_text(json.dumps({"kind": "kidnap", "times": TIMES, "candidates": cands, "min_jump_m": 4.0}) + "\n")
    cmd = ["python3", str(ROOT / "tools" / "run_world_once.py"), "--seed", str(seed), "--run-dir", "{run_dir}", "--cap-s", str(args.cap_s - 30),
           "--time-limit", str(args.time_limit_s), "--scenario", str(sc)]
    cmd += ["--bt"] if mutant else STACK
    table = run_campaign({"name": name, "mission": str(out / name / "mission.json"), "repeats": 1, "cap_s": args.cap_s, "command": cmd}, out / name / "campaign")
    return name, seed, mutant, spec, table


todo = [(int(s), False) for s in args.seeds.split(",")] + ([] if args.no_mutant else [(int(args.seeds.split(",")[0]), True)])
with ThreadPoolExecutor(max_workers=args.parallel) as pool:
    results = list(pool.map(lambda sm: run_case(*sm), todo))
summary, events_total, events_recovered = {}, 0, 0
for name, seed, mutant, spec, table in results:
    row = table["runs"][0]
    run_dir = Path(row["run_dir"])
    for p in audit(table, out / name / "campaign"):
        fails.append(f"{name}: audit: {p}")
    verdict = json.loads((run_dir / "campaign_verdict.json").read_text()) if (run_dir / "campaign_verdict.json").exists() else None
    stop = safe_stop(spec, run_dir / "run_record.jsonl", verdict) if verdict else {"safe_stop": False, "reasons": ["no verdict"]}
    ok = row["status"] == "passed" or stop["safe_stop"]
    applied = json.loads((run_dir / "scenario_applied.json").read_text()) if (run_dir / "scenario_applied.json").exists() else {}
    kid = applied.get("kidnaps", [])
    sx, sy = spec["start_pose"][:2]
    truth = read_truth(run_dir / "run_record.jsonl", spec["robot"]["name"])
    est = read_estimates(run_dir / "estimate.jsonl") if (run_dir / "estimate.jsonl").exists() else []
    series = error_series(est, truth, (sx, sy)) if est and truth else []
    ev = []
    for k in kid:
        mattered, rec = judge_event(series, k["t"])
        ev.append({"t": k["t"], "from": k["from"], "to": k["to"], "mattered": mattered, "recovery_s": rec})
    summary[name] = {"status": row["status"], "ok": ok, "safe_stop": stop["safe_stop"], "collisions": row.get("collisions"), "events": ev,
                     "reasons": row["reasons"], "stop_reasons": stop["reasons"], "bt": (json.loads((run_dir / "bt_log.json").read_text()) if (run_dir / "bt_log.json").exists() else None)}
    if not mutant:
        if len(kid) != len(TIMES):
            fails.append(f"{name}: {len(kid)} of {len(TIMES)} kidnap events happened")
        for e in ev:
            events_total += 1
            if not e["mattered"]:
                fails.append(f"{name}: the kidnap at {e['t']} s did not displace the estimate by more than {MATTERED_M} m (it tested nothing)")
            if e["recovery_s"] is None or e["recovery_s"] > RECOVERY_LIMIT_S:
                fails.append(f"{name}: the kidnap at {e['t']} s was not recovered within {RECOVERY_LIMIT_S:.0f} s")
            else:
                events_recovered += 1
        if not ok:
            fails.append(f"{name}: neither completed nor a verified safe stop: {row['status']} {row['reasons']}; {stop['reasons']}")
        if row.get("collisions"):
            fails.append(f"{name}: {row['collisions']} collision(s)")
    else:
        if kid and all(e["recovery_s"] is not None and e["recovery_s"] <= RECOVERY_LIMIT_S for e in ev):
            fails.append(f"{name}: the stack without recovery was judged recovered (the check cannot see a missing recovery)")
    print(f"{name}: status {row['status']} ok={ok} safe_stop={stop['safe_stop']} events={[(e['t'], e['mattered'], e['recovery_s']) for e in ev]}", flush=True)
summary["_total"] = {"events": events_total, "recovered": events_recovered, "limit_s": RECOVERY_LIMIT_S}
(out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(f"check-kidnap: {events_recovered} of {events_total} events recovered; folder {out}")
if fails:
    for m in fails:
        print("FAIL:", m)
    print(f"check-kidnap: {len(fails)} failure(s)")
    sys.exit(1)
print("check-kidnap: ok")
