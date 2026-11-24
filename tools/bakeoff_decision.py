#!/usr/bin/env python3
"""Ticket 30: apply the fixed rule (acceptance/bakeoff_rule.json) to the newest non-dev result of every candidate and print the table.
--write FILE stores the decision as JSON. The rule's glim step and any candidate without a result are reported, never silently skipped."""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_bakeoff import rule as rulemod  # noqa: E402
from patrol_bakeoff.extra import latest_results  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--write", default="")
args = ap.parse_args()
rule = rulemod.load_rule(ROOT)
found = latest_results(ROOT / "outputs/bakeoff", rule["seeds"])
per = {n: by for n, (_, by) in found.items()}
d = rulemod.decide(per, rule)
glim = rulemod.glim_status(d, rule, rule["candidates"])
seeds = [str(s) for s in rule["seeds"]]
print(f"rule sha256 {rulemod.rule_sha256(ROOT)[:12]}; results from {', '.join(f'{n}: {found[n][0]}' for n in found)}")
print(f"{'candidate':10} {'ATE ' + '/'.join(seeds):28} {'mean':>6} {'real-time x':>12} {'cores':>6}  verdict")
for n in rule["candidates"]:
    if n not in per:
        print(f"{n:10} {'no result':28} {'':>6} {'':>12} {'':>6}  NOT RUN")
        continue
    ates = [per[n][s]["ate_rmse"] for s in seeds]
    rtf = min(per[n][s]["real_time_factor"] for s in seeds)
    cpu = max(per[n][s]["cpu_cores"] for s in seeds)
    verdict = d["disqualified"].get(n, "eligible" + (" <- WINNER" if n == d["winner"] else ""))
    print(f"{n:10} {' '.join(f'{a:.3f}' for a in ates):28} {sum(ates) / len(ates):6.3f} {rtf:12.1f} {cpu:6.2f}  {verdict}")
print(f"winner among the candidates with a result: {d['winner']}")
print(f"glim step of the rule (every candidate fails real time or has mean ATE > {rule['max_useful_ate_m']} m): {glim}")
if args.write:
    out = {"rule_sha256": rulemod.rule_sha256(ROOT), "winner": d["winner"], "ranking": d["ranking"], "disqualified": d["disqualified"],
           "glim": glim, "not_run": [n for n in rule["candidates"] if n not in per], "results": {n: found[n][0] for n in found}}
    Path(args.write).write_text(json.dumps(out, indent=1) + "\n")
