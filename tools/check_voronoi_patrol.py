#!/usr/bin/env python3
"""check-voronoi-patrol (ticket 34): the Voronoi patrol against waypoint following on the development benchmark.

Pass rule (written before the FollowPath runs; patrol_h2h.compare.voronoi_patrol_failures): same worlds and repeats; the patrol completes; the worst
clearance over all worlds is at least the baseline's; every world takes at most 1.2 times the baseline's mission time; no collision.
How many worlds have less clearance than the baseline is printed but not part of the rule.
usage: check_voronoi_patrol.py --own outputs/benchmarks/dev-voronoi-... [--baseline outputs/benchmarks/dev-20261123-213023]
The own folder comes from: tools/run_benchmark_dev.sh --command-extra=--voronoi (100 runs, about 2 h).
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_h2h.compare import compare, markdown, voronoi_patrol_failures  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--own", required=True)
ap.add_argument("--baseline", default=str(ROOT / "outputs/benchmarks/dev-20261123-213023"))
args = ap.parse_args()
own = Path(args.own)
bt, ot = json.loads((Path(args.baseline) / "table.json").read_text()), json.loads((own / "table.json").read_text())
problems = [f"{k} differ: baseline {bt['total'][k]}, own {ot['total'][k]}" for k in ("repeats", "seeds") if bt["total"][k] != ot["total"][k]]
cmp = compare(bt, ot)
problems += cmp["problems"]
legs = sorted(own.glob("gen_s*/run-*/route_legs.json"))
if len(legs) < sum(w["passed"] for w in ot["worlds"]):
    problems.append(f"only {len(legs)} runs have a route_legs.json: not every run used the Voronoi planner")
problems += voronoi_patrol_failures(cmp)
(own / "head_to_head.json").write_text(json.dumps(cmp, indent=1) + "\n")
(own / "head_to_head.md").write_text(markdown(cmp, "Voronoi patrol"))
print(markdown(cmp, "Voronoi patrol"))
lower = sum(1 for r in cmp["worlds"] if r["clearance_own"] is not None and r["clearance_base"] is not None and r["clearance_own"] < r["clearance_base"])
print(f"worlds with less clearance than the baseline: {lower} of {len(cmp['worlds'])} (reported, not gated)")
for p in problems:
    print("FAIL:", p)
if problems:
    print(f"check-voronoi-patrol: {len(problems)} failure(s)")
    sys.exit(1)
print("check-voronoi-patrol: ok")
