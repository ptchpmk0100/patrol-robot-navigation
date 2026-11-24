#!/usr/bin/env python3
"""check-bt (ticket 35): the patrol behaviour tree on a corridor that is blocked 25 s into the mission (seeds 200 to 204, 2 repeats).

The blocker makes some stops unreachable (the evaluator decides which, from the world geometry). Exit 0 only if, in every run:
  - the tree finished (bt_log.json finished) and the mission did not hang (no time limit, no abort), 0 collisions;
  - every stop the tree did not visit is recorded as skipped WITH a reason, and every stop the evaluator calls unreachable is skipped in the tree log;
  - the verdict carries idleness for every checkpoint;
  - the mission ends at the dock whenever the evaluator says the dock is still reachable;
  and at least one run had an unreachable checkpoint (otherwise the scenario tested nothing).
Output: outputs/bt/<time>/ (campaign folders, summary.json).
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_campaign import audit, run_campaign  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402
from patrol_worlds.scenarios import apply_scenario  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="200,201,202,203,204")
ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--parallel", type=int, default=2)
ap.add_argument("--time-limit-s", type=float, default=420.0)
ap.add_argument("--cap-s", type=float, default=480.0)
args = ap.parse_args()
out = ROOT / "outputs" / "bt" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
fails, jobs = [], []
for seed in [int(s) for s in args.seeds.split(",")]:
    world = g.generate(seed)
    scenario = {"kind": "block", "t": 25.0, "x": 0.0, "size": [0.4, round(world["corridor_width"] + 0.1, 2)], "min_robot_distance": 2.5}
    name = f"block_s{seed}"
    d = g.write_world(world, out / "worlds" / name)
    m = json.loads((d / "mission.json").read_text())
    m["time_limit_s"] = args.time_limit_s
    (d / "mission.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    apply_scenario(d, scenario)
    sfile = out / "worlds" / f"{name}.scenario.json"
    sfile.write_text(json.dumps(scenario) + "\n")
    cmd = ["python3", str(ROOT / "tools" / "run_world_once.py"), "--seed", str(seed), "--run-dir", "{run_dir}", "--cap-s", str(args.cap_s - 30),
           "--time-limit", str(args.time_limit_s), "--scenario", str(sfile), "--bt"]
    jobs.append((name, {"name": name, "mission": str(d / "mission.json"), "repeats": args.repeats, "cap_s": args.cap_s, "command": cmd}))
with ThreadPoolExecutor(max_workers=args.parallel) as pool:
    results = list(pool.map(lambda j: (j[0], run_campaign(j[1], out / j[0])), jobs))
summary, any_unreachable, dock_ok, dock_total = {}, False, 0, 0
for name, table in results:
    for p in audit(table, out / name):
        fails.append(f"{name}: audit: {p}")
    for r in table["runs"]:
        tag = f"{name} run {r['index']}"
        rd = Path(r["run_dir"])
        v = json.loads((rd / "campaign_verdict.json").read_text()) if (rd / "campaign_verdict.json").exists() else {}
        bt = json.loads((rd / "bt_log.json").read_text()) if (rd / "bt_log.json").exists() else None
        if r["status"] == "failed_start":
            fails.append(f"{tag}: failed start (counted as a failed run)")
            continue
        if bt is None or not bt.get("finished"):
            fails.append(f"{tag}: the tree did not finish")
            continue
        if r["status"] == "aborted" or r["capped"] or "time_limit" in r["reasons"]:
            fails.append(f"{tag}: hang (status {r['status']}, reasons {r['reasons']})")
        if (r.get("collisions") or 0) > 0:
            fails.append(f"{tag}: {r['collisions']} collision(s)")
        stops = bt["checkpoints"] + [bt["dock"]]
        for s in stops:
            if s["status"] != "visited" and not s.get("reason"):
                fails.append(f"{tag}: {s['id']} is {s['status']} without a reason")
        by = {s["id"]: s for s in stops}
        for cid in v.get("unreachable", []):
            any_unreachable = True
            if by.get(cid, {}).get("status") != "skipped":
                fails.append(f"{tag}: the evaluator calls {cid} unreachable but the tree log says {by.get(cid, {}).get('status')}")
        if set(v.get("idleness", {})) != {c["id"] for c in bt["checkpoints"]}:
            fails.append(f"{tag}: the verdict has no idleness for every checkpoint")
        if not v.get("dock_unreachable"):
            dock_total += 1
            if v.get("dock_reached"):
                dock_ok += 1
            else:
                fails.append(f"{tag}: the dock was reachable but the mission did not end there (tree dock {bt['dock']['status']}, reason {bt['dock'].get('reason')})")
        summary[tag] = {"status": r["status"], "unreachable": v.get("unreachable"), "dock_unreachable": v.get("dock_unreachable"), "dock_reached": v.get("dock_reached"),
                        "tree": {s["id"]: [s["status"], s.get("reason", ""), s["attempts"]] for s in stops}, "idleness": v.get("idleness")}
if not any_unreachable:
    fails.append("no run had an unreachable checkpoint: the scenario tested nothing")
summary["_total"] = {"dock_reached_when_reachable": f"{dock_ok} of {dock_total}"}
(out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(f"check-bt: dock reached in {dock_ok} of {dock_total} runs where it was reachable; folder {out}")
if fails:
    for m_ in fails:
        print("FAIL:", m_)
    print(f"check-bt: {len(fails)} failure(s)")
    sys.exit(1)
print("check-bt: ok")
