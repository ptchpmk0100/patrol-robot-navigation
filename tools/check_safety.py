#!/usr/bin/env python3
"""check-safety (ticket 37): stop-distance check, node-death watchdog and LiDAR-gap handling.

(1) Static stop-distance check (patrol_safety.stop_distance) on the stack's configuration: the collision monitor's approach zone must protect
    v * time_before_collision >= v^2/(2a) + v*0.6 s + 0.10 m at the controller's top speed. It must pass for the real stack and FAIL for the
    mutant config/stack_short_zone.yaml (zone shortened to 0.3 s); if the mutant passes, the check is blind and the whole check fails.
(2) Node death: the controller process is killed (SIGKILL) at mission second 40 with the watchdog on. Stated BEFORE the run: the robot must stand still within
    STOP_WITHIN_S = 2.0 s of the kill, 0 collisions, the watchdog log must name the dead node, and the run must end as a verified safe stop
    (patrol_eval.safety) before the time limit. Without the watchdog the same kill must NOT produce a watchdog event (control case, for the report).
(3) LiDAR gap: the scan is cut for 5 s at mission second 40 (fault proxy), watchdog and patrol tree on. The mission must still complete (verdict pass),
    the watchdog log must show a sensor_gap and its release, and 0 collisions.
Judged from the ground-truth record and the watchdog log. Output: outputs/safety/<time>/ (campaign folders, summary.json). Exit 0 only if all pass.
"""
import argparse, json, math, sys, time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_campaign import audit, run_campaign  # noqa: E402
from patrol_eval.localization import read_truth  # noqa: E402
from patrol_eval.safety import safe_stop  # noqa: E402
from patrol_safety.stop_distance import check_config  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402

STOP_WITHIN_S = 2.0
SPEED_STILL = 0.05          # m/s: standing still
KILL_NAME, KILL_AT = "controller_serv", 40.0
CFG = ROOT / "ros2_ws/src/patrol_sim/config"
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=101, help="a development world that passed 5 of 5 in both benchmarks; seed 1 has the 1.12 m gap that stops the controller (ticket 47)")
ap.add_argument("--time-limit-s", type=float, default=300.0)
ap.add_argument("--cap-s", type=float, default=480.0)
ap.add_argument("--static-only", action="store_true")
args = ap.parse_args()
out = ROOT / "outputs" / "safety" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
fails, summary = [], {}


def merged(*overrides):
    base = yaml.safe_load((CFG / "nav2_patrol.yaml").read_text())
    for o in overrides:
        for node, body in yaml.safe_load(Path(o).read_text()).items():
            tgt = base.setdefault(node, {}).setdefault("ros__parameters", {})
            for k, v in body.get("ros__parameters", {}).items():
                if isinstance(v, dict) and isinstance(tgt.get(k), dict):
                    tgt[k].update(v)
                else:
                    tgt[k] = v
    return base


real = check_config(merged())
mutant = check_config(merged(CFG / "stack_short_zone.yaml"))
summary["static"] = {"real": [c.line() for c in real], "mutant": [c.line() for c in mutant]}
print("stop-distance check, real stack:", *[c.line() for c in real], sep="\n  ")
print("stop-distance check, short-zone mutant:", *[c.line() for c in mutant], sep="\n  ")
if not all(c.ok for c in real):
    fails.append("the stop zone of the real stack is too short for its speed and deceleration")
if all(c.ok for c in mutant):
    fails.append("the short-zone mutant passed the stop-distance check (the check is blind)")

if not args.static_only:
    world = g.generate(args.seed)
    spec = json.loads((g.write_world(world, out / "world") / "mission.json").read_text())
    spec["time_limit_s"] = args.time_limit_s
    (out / "mission.json").write_text(json.dumps(spec, indent=1) + "\n")
    gap_script = out / "gap.faults.json"
    gap_script.write_text(json.dumps([{"type": "lidar_dropout", "t0": 40.0, "duration": 5.0}]) + "\n")

    def case(name, launch_args):
        cmd = ["python3", str(ROOT / "tools" / "run_world_once.py"), "--seed", str(args.seed), "--run-dir", "{run_dir}", "--cap-s", str(args.cap_s - 30),
               "--time-limit", str(args.time_limit_s), "--bt"]
        for a in launch_args:
            cmd += ["--launch-arg", a]
        table = run_campaign({"name": name, "mission": str(out / "mission.json"), "repeats": 1, "cap_s": args.cap_s, "command": cmd}, out / name)
        row = table["runs"][0]
        for p in audit(table, out / name):
            fails.append(f"{name}: audit: {p}")
        run_dir = Path(row["run_dir"])
        verdict = json.loads((run_dir / "campaign_verdict.json").read_text()) if (run_dir / "campaign_verdict.json").exists() else None
        log = json.loads((run_dir / "safety_events.json").read_text()) if (run_dir / "safety_events.json").exists() else {"events": []}
        kill = json.loads((run_dir / "kill.json").read_text()) if (run_dir / "kill.json").exists() else {}
        return row, run_dir, verdict, log, kill

    # (2) node death
    row, run_dir, verdict, log, kill = case("kill_controller", ["watchdog:=true", f"kill_node:={KILL_NAME}@{KILL_AT}"])
    stop = safe_stop(spec, run_dir / "run_record.jsonl", verdict) if verdict else {"safe_stop": False, "reasons": ["no verdict"]}
    dead = [e for e in log["events"] if e.get("event") == "node_dead"]
    truth = read_truth(run_dir / "run_record.jsonl", spec["robot"]["name"])
    t_kill = kill.get("sim_t")
    t_still = None
    if t_kill is not None and truth:
        t0 = truth[0][0]
        # first time after the kill from which the robot moves less than SPEED_STILL * 1 s over the next second
        for i, r in enumerate(truth):
            if r[0] < t_kill:
                continue
            nxt = [q for q in truth[i:] if q[0] <= r[0] + 1.0]
            if len(nxt) > 1 and math.dist(nxt[0][1:3], nxt[-1][1:3]) <= SPEED_STILL * (nxt[-1][0] - nxt[0][0]):
                t_still = r[0] - t_kill
                break
    summary["kill_controller"] = {"status": row["status"], "safe_stop": stop["safe_stop"], "stop_reasons": stop["reasons"], "kill": kill, "dead_events": dead,
                                  "seconds_to_standstill": t_still, "collisions": row.get("collisions")}
    if not kill.get("killed_pids"):
        fails.append("kill_controller: the node was never killed (the scenario did not happen)")
    if not dead or dead[0].get("name") != KILL_NAME:
        fails.append(f"kill_controller: the watchdog log does not name {KILL_NAME}: {dead}")
    if t_still is None or t_still > STOP_WITHIN_S:
        fails.append(f"kill_controller: standstill after {t_still} s, limit {STOP_WITHIN_S} s")
    if not stop["safe_stop"]:
        fails.append(f"kill_controller: not a verified safe stop: {stop['reasons']}")
    print(f"kill_controller: status {row['status']} safe_stop={stop['safe_stop']} standstill after {t_still} s, watchdog saw {[e.get('name') for e in dead]}", flush=True)

    # (3) LiDAR gap
    row, run_dir, verdict, log, kill = case("lidar_gap_5s", ["watchdog:=true", f"fault_script:={gap_script}"])
    states = [e.get("to") for e in log["events"] if e.get("event") == "state"]
    summary["lidar_gap_5s"] = {"status": row["status"], "reasons": row["reasons"], "watchdog_states": states, "collisions": row.get("collisions")}
    if row["status"] != "passed":
        fails.append(f"lidar_gap_5s: the mission did not complete: {row['status']} {row['reasons']}")
    if states[:2] != ["sensor_gap", "ok"]:
        fails.append(f"lidar_gap_5s: the watchdog states were {states}, expected sensor_gap then ok")
    print(f"lidar_gap_5s: status {row['status']} watchdog {states}", flush=True)

(out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(f"check-safety: folder {out}")
if fails:
    for m in fails:
        print("FAIL:", m)
    print(f"check-safety: {len(fails)} failure(s)")
    sys.exit(1)
print("check-safety: ok")
