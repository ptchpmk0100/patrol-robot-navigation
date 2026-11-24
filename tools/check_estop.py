#!/usr/bin/env python3
"""check-estop (ticket 24, gate restated 2026-11-18): the baseline's reaction when an obstacle appears straight ahead of the driving robot.

Scenario: 15 s into the mission, as soon as the robot drives at 0.5 m/s or more, a 0.4 x 0.8 m obstacle appears with a 1.0 m gap in
front of the robot's front face (patrol_worlds.scenarios "appear_ahead"). Measured from the ground-truth record only.

TARGET, stated BEFORE any run, from the speed and deceleration of the configured stack:
  speed v = 0.60 m/s (regulated pure pursuit desired_linear_vel), velocity smoother max deceleration a = 1.5 m/s^2,
  braking distance v^2 / (2 a) = 0.6^2 / 3.0 = 0.12 m, plus a 0.6 s allowance for detection (collision monitor), the command chain and
  the controller cycle: 0.6 s x 0.6 m/s = 0.36 m; 0.12 + 0.36 = 0.48 m  ->  TARGET_M = 0.50 m, TARGET_S = 3.0 s (standstill).
The two runs of 2026-11-18 (outputs/estop/20261118-054201 and -055233) showed that the baseline does not meet this target (standstill after
0.69 to 0.94 m): it brakes within about a second, then the planner re-plans around the obstacle and drives on.

GATE (decision of Khoi at the phase 1 review, taking the recommendation): exit 0 only if, in each of the repeats, the scenario triggered, the
robot halted, never touched the obstacle, and had at least MIN_CLEARANCE_M between its footprint and the obstacle when it first halted
(the braking margin). The target distance and time are still measured and reported; --strict makes them part of the gate again (the old rule).
The closest approach over the whole run (the avoidance manoeuvre after the stop) is reported too; it is not gated.
Output: outputs/estop/<time>/ (campaign folder, stops.json).
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_campaign import audit, run_campaign  # noqa: E402
from patrol_eval.estop import clearances, measure_stop  # noqa: E402
from patrol_eval.metrics import _poses  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402
from patrol_worlds.demo import load_track  # noqa: E402
from patrol_worlds.scenarios import apply_scenario  # noqa: E402

TARGET_M = 0.50
TARGET_S = 3.0
MIN_CLEARANCE_M = 0.10
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--cap-s", type=float, default=300.0)
ap.add_argument("--launch-arg", action="append", default=[], help="extra launch argument NAME:=VALUE for every run (ticket 37: nav_params:=...stack_estop_zone.yaml)")
ap.add_argument("--strict", action="store_true", help="also fail a run that misses the target distance or time (the rule before 2026-11-18)")
ap.add_argument("--store-baseline", action="store_true", help="write benchmarks/estop_baseline.{json,md} with the numbers and the verdict (also when the check fails)")
args = ap.parse_args()
out = ROOT / "outputs" / "estop" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
fails = []
scenario = {"kind": "appear_ahead", "t": 15.0, "gap_m": 1.0, "min_speed": 0.5, "size": [0.4, 0.8]}
d = g.write_world(g.generate(args.seed), out / "worlds")
m = json.loads((d / "mission.json").read_text())
m["time_limit_s"] = 90.0
(d / "mission.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
apply_scenario(d, scenario)
robot_half = (m["robot"]["half_length"], m["robot"]["half_width"])
sfile = out / "scenario.json"
sfile.write_text(json.dumps(scenario) + "\n")
cmd = ["python3", str(ROOT / "tools" / "run_world_once.py"), "--seed", str(args.seed), "--run-dir", "{run_dir}", "--cap-s", str(args.cap_s - 30),
       "--time-limit", "90", "--scenario", str(sfile)] + [x for a in args.launch_arg for x in ("--launch-arg", a)]
table = run_campaign({"name": "estop", "mission": str(d / "mission.json"), "repeats": args.repeats, "cap_s": args.cap_s, "command": cmd}, out / "estop")
for p in audit(table, out / "estop"):
    fails.append(f"audit: {p}")


def _r(x):
    return None if x is None else round(x, 3)


def measure(run_dir):
    applied = json.loads((run_dir / "scenario_applied.json").read_text()) if (run_dir / "scenario_applied.json").exists() else {}
    trig = applied.get("trigger")
    if not trig:
        return {"error": "the obstacle never appeared (robot never reached the trigger speed)"}
    m = measure_stop(_poses(run_dir / "run_record.jsonl", "patrol_bot"), trig["t"])
    base = {"trigger_t": trig["t"], "trigger_speed": round(trig["robot"]["speed"], 3), "first_halt_distance_m": _r(m.get("first_halt_distance_m")),
            "first_halt_time_s": _r(m.get("first_halt_time_s"))}
    if m.get("first_halt_time_s") is None:
        return {**base, "error": "the robot never halted after the obstacle appeared"}
    tr = load_track(run_dir / "run_record.jsonl")
    at_halt, whole = clearances(tr["t"], tr["x"], tr["y"], tr["yaw"], trig["t"], trig["t"] + m["first_halt_time_s"],
                                tuple(trig["blocker_pose"]), tuple(scenario["size"]), robot_half)
    vpath = run_dir / "campaign_verdict.json"
    v = json.loads(vpath.read_text()) if vpath.exists() else {}
    out_ = {**base, "clearance_at_first_halt_m": _r(at_halt), "closest_approach_m": _r(whole),
            "collided_with_obstacle": "blocker" in v.get("collided_with", [])}
    if "error" in m:
        return {**out_, "standstill": False, "error_standstill": m["error"]}
    return {**out_, "standstill": True, "stop_distance_m": _r(m["stop_distance_m"]), "stop_time_s": _r(m["stop_time_s"])}


stops = []
for r in table["runs"]:
    s = measure(Path(r["run_dir"]))
    s["run"] = r["index"]
    s["meets_target"] = bool(s.get("standstill") and s["stop_distance_m"] <= TARGET_M and s["stop_time_s"] <= TARGET_S)
    stops.append(s)
    if "error" in s:
        fails.append(f"run {r['index']}: {s['error']}")
        continue
    if s["collided_with_obstacle"] or s["closest_approach_m"] <= 0.0:
        fails.append(f"run {r['index']}: the robot hit the obstacle")
    if s["clearance_at_first_halt_m"] < MIN_CLEARANCE_M:
        fails.append(f"run {r['index']}: only {s['clearance_at_first_halt_m']} m left to the obstacle when the robot halted (at least {MIN_CLEARANCE_M} m wanted)")
    if args.strict:
        if not s.get("standstill"):
            fails.append(f"run {r['index']}: no standstill")
        elif not s["meets_target"]:
            fails.append(f"run {r['index']}: standstill after {s['stop_distance_m']} m and {s['stop_time_s']} s (target {TARGET_M} m, {TARGET_S} s)")
met = sum(s["meets_target"] for s in stops)
(out / "stops.json").write_text(json.dumps({"target_m": TARGET_M, "target_s": TARGET_S, "min_clearance_m": MIN_CLEARANCE_M, "strict": args.strict,
                                            "scenario": scenario, "stops": stops}, indent=1) + "\n")
for s in stops:
    print(s)
print(f"check-estop: target {TARGET_M} m / {TARGET_S} s met in {met} of {len(stops)} runs (reported, {'gated' if args.strict else 'not gated'})")
print(f"check-estop: folder {out}")
if args.store_baseline:
    cell = lambda s, k: s.get(k, "-")      # noqa: E731
    rows = "\n".join(f"| {s['run']} | {cell(s, 'trigger_speed')} | {cell(s, 'first_halt_distance_m')} | {cell(s, 'first_halt_time_s')} | "
                     f"{cell(s, 'clearance_at_first_halt_m')} | {cell(s, 'stop_distance_m')} | {cell(s, 'stop_time_s')} | {cell(s, 'closest_approach_m')} | "
                     f"{'yes' if s['meets_target'] else 'no'} | {cell(s, 'collided_with_obstacle')} |" for s in stops)
    doc = {"schema": 2, "kind": "estop_baseline", "seed": args.seed, "target_m": TARGET_M, "target_s": TARGET_S, "min_clearance_m": MIN_CLEARANCE_M,
           "strict": args.strict, "scenario": scenario, "verdict": "fail" if fails else "pass", "failures": fails, "target_met_runs": met, "stops": stops,
           "source_folder": str(out.relative_to(ROOT))}
    (ROOT / "benchmarks").mkdir(exist_ok=True)
    (ROOT / "benchmarks" / "estop_baseline.json").write_text(json.dumps(doc, indent=1) + "\n")
    (ROOT / "benchmarks" / "estop_baseline.md").write_text(
        f"# Emergency stop: nav2 baseline\n\nSeed {args.seed}, {len(stops)} repeats. Obstacle 0.4 x 0.8 m appears 1.0 m ahead of the robot's front at >= 0.5 m/s.\n\n"
        f"Gate: the robot halts, never touches the obstacle, and has at least {MIN_CLEARANCE_M} m of clearance at the first halt. Verdict: "
        f"**{doc['verdict']}** ({len(fails)} failure(s)).\n"
        f"Target written before the runs (reported, not gated unless --strict): standstill within {TARGET_M} m and {TARGET_S} s; met in {met} of {len(stops)} runs.\n\n"
        "First halt = speed under 0.05 m/s for 0.2 s (the braking reaction). Standstill = under 0.02 m/s for 1 s (stopped and stays stopped); in between, the planner "
        "may re-plan around the obstacle and drive on. Clearance = distance between the robot's footprint and the obstacle, from the ground-truth poses: at the first "
        "halt (the braking margin) and the closest approach over the rest of the run (the avoidance manoeuvre; not gated).\n\n"
        "| run | speed at trigger m/s | first halt m | first halt s | clearance at halt m | standstill m | standstill s | closest approach m | meets target | hit obstacle |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n" + rows + "\n")
    print("check-estop: baseline written to benchmarks/estop_baseline.{json,md}")
if fails:
    for m_ in fails:
        print("FAIL:", m_)
    print(f"check-estop: {len(fails)} failure(s)")
    sys.exit(1)
print("check-estop: ok")
