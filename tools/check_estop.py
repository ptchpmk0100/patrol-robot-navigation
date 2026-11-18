#!/usr/bin/env python3
"""check-estop (ticket 24): stop distance and time of the baseline when an obstacle appears straight ahead of the driving robot.

The limit is stated BEFORE any run, from speed and deceleration of the configured stack:
  speed v = 0.60 m/s (regulated pure pursuit desired_linear_vel), velocity smoother max deceleration a = 1.5 m/s^2,
  braking distance v^2 / (2 a) = 0.6^2 / 3.0 = 0.12 m, plus a 0.6 s allowance for detection (collision monitor), the command chain and
  the controller cycle: 0.6 s x 0.6 m/s = 0.36 m; 0.12 + 0.36 = 0.48 m  ->  STOP_LIMIT_M = 0.50 m, STOP_LIMIT_S = 3.0 s.
Scenario: 15 s into the mission, as soon as the robot drives at 0.5 m/s or more, a 0.4 x 0.8 m obstacle appears with a 1.0 m gap in
front of the robot's front face (patrol_worlds.scenarios "appear_ahead"). Measured from the ground-truth record: the distance travelled and
the time from the trigger to standstill (speed under 0.02 m/s for 1 s), and whether the robot touched the obstacle.
Exit 0 only if, in each of 5 repeats: the scenario triggered, the robot came to a standstill within STOP_LIMIT_S, travelled at most
STOP_LIMIT_M from the trigger, and had no collision. Output: outputs/estop/<time>/ (campaign folder, stops.json).
"""
import argparse, json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_campaign import audit, run_campaign  # noqa: E402
from patrol_eval.estop import measure_stop  # noqa: E402
from patrol_eval.metrics import _poses  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402
from patrol_worlds.scenarios import apply_scenario  # noqa: E402

STOP_LIMIT_M = 0.50
STOP_LIMIT_S = 3.0
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--cap-s", type=float, default=300.0)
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
sfile = out / "scenario.json"
sfile.write_text(json.dumps(scenario) + "\n")
cmd = ["python3", str(ROOT / "tools" / "run_world_once.py"), "--seed", str(args.seed), "--run-dir", "{run_dir}", "--cap-s", str(args.cap_s - 30),
       "--time-limit", "90", "--scenario", str(sfile)]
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
    if "error" in m:
        return {**m, "trigger_speed": trig["robot"]["speed"], "first_halt_distance_m": _r(m.get("first_halt_distance_m")), "first_halt_time_s": _r(m.get("first_halt_time_s"))}
    vpath = run_dir / "campaign_verdict.json"
    v = json.loads(vpath.read_text()) if vpath.exists() else {}
    gap_left = trig["gap_m"] - math.dist((trig["robot"]["x"], trig["robot"]["y"]), m["standstill_xy"])
    return {"trigger_t": trig["t"], "trigger_speed": round(trig["robot"]["speed"], 3), "stop_distance_m": round(m["stop_distance_m"], 3),
            "stop_time_s": round(m["stop_time_s"], 3), "first_halt_distance_m": _r(m["first_halt_distance_m"]), "first_halt_time_s": _r(m["first_halt_time_s"]),
            "gap_left_m": round(gap_left, 3), "collided_with_obstacle": "blocker" in v.get("collided_with", [])}


stops = []
for r in table["runs"]:
    s = measure(Path(r["run_dir"]))
    s["run"] = r["index"]
    stops.append(s)
    if "error" in s:
        fails.append(f"run {r['index']}: {s['error']}")
        continue
    if s["stop_distance_m"] > STOP_LIMIT_M:
        fails.append(f"run {r['index']}: stop distance {s['stop_distance_m']} m exceeds {STOP_LIMIT_M} m")
    if s["stop_time_s"] > STOP_LIMIT_S:
        fails.append(f"run {r['index']}: stop time {s['stop_time_s']} s exceeds {STOP_LIMIT_S} s")
    if s["collided_with_obstacle"]:
        fails.append(f"run {r['index']}: the robot hit the obstacle")
(out / "stops.json").write_text(json.dumps({"limit_m": STOP_LIMIT_M, "limit_s": STOP_LIMIT_S, "scenario": scenario, "stops": stops}, indent=1) + "\n")
for s in stops:
    print(s)
print(f"check-estop: folder {out}")
if args.store_baseline:
    ok = [s for s in stops if "error" not in s]
    rows = "\n".join(f"| {s['run']} | {s.get('trigger_speed')} | {s.get('first_halt_distance_m')} | {s.get('first_halt_time_s')} | "
                     f"{s.get('stop_distance_m', 'no standstill')} | {s.get('stop_time_s', '')} | {s.get('gap_left_m', '')} | {s.get('collided_with_obstacle', '')} |" for s in stops)
    doc = {"schema": 1, "kind": "estop_baseline", "seed": args.seed, "limit_m": STOP_LIMIT_M, "limit_s": STOP_LIMIT_S, "scenario": scenario,
           "verdict": "fail" if fails else "pass", "failures": fails, "stops": stops, "source_folder": str(out.relative_to(ROOT))}
    (ROOT / "benchmarks").mkdir(exist_ok=True)
    (ROOT / "benchmarks" / "estop_baseline.json").write_text(json.dumps(doc, indent=1) + "\n")
    (ROOT / "benchmarks" / "estop_baseline.md").write_text(
        f"# Emergency stop: nav2 baseline\n\nSeed {args.seed}, {len(stops)} repeats. Obstacle 0.4 x 0.8 m appears 1.0 m ahead of the robot's front at >= 0.5 m/s.\n"
        f"Stated limit (before the runs): standstill within {STOP_LIMIT_M} m and {STOP_LIMIT_S} s. Verdict: **{doc['verdict']}**"
        f" ({len(fails)} failure(s)).\n\n"
        "First halt = speed under 0.05 m/s for 0.2 s (the braking reaction). Standstill = under 0.02 m/s for 1 s (stopped and stays stopped);"
        " in between, the planner may re-plan around the obstacle and drive on. gap_left = distance from the robot to the obstacle's near"
        " face at standstill (negative: the robot is past that line).\n\n"
        "| run | speed at trigger m/s | first halt m | first halt s | standstill m | standstill s | gap left m | hit obstacle |\n|---|---|---|---|---|---|---|---|\n"
        + rows + "\n")
    print("check-estop: baseline written to benchmarks/estop_baseline.{json,md}")
if fails:
    for m_ in fails:
        print("FAIL:", m_)
    print(f"check-estop: {len(fails)} failure(s)")
    sys.exit(1)
print("check-estop: ok")
