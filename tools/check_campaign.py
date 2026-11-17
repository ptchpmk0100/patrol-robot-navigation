#!/usr/bin/env python3
"""check-campaign (ticket 17): run the ticket 16 mission 5 times through the campaign runner and audit the table.

Exit 0 only if ALL hold; every failure is printed and the exit status is 1:
  - the campaign self-tests pass (tests/test_campaign.py: a hung stack is aborted at the cap and counted failed, a failed
    start is kept, an output folder is never overwritten, the audit catches dropped, mislabelled and uncapped rows),
  - the table has one row per planned run (none missing), the audit of the table against the run folders finds no problem
    (no failed start dropped, every capped run recorded as aborted, every pass re-derived from its record),
  - no stray simulator process is left behind.
A run that fails is a result, not a check failure: the pass rate and the spread are printed and written next to the table.
Output folder: outputs/campaigns/<name>-<time>/ (rows.jsonl, table.json, table.md, spread.json, spread.md, run-NN/).
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_campaign import audit, run_campaign, spread_report  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--campaign", default=str(ROOT / "campaigns" / "patrol_fixed.json"))
ap.add_argument("--repeats", type=int, help="override the number of repeats (the ticket's check uses the file's value)")
ap.add_argument("--skip-selftests", action="store_true")
args = ap.parse_args()
spec = json.loads(Path(args.campaign).read_text())
spec["mission"] = str((ROOT / spec["mission"]).resolve())
spec["command"] = [str(ROOT / a) if a.endswith(".py") and not a.startswith("/") else a for a in spec["command"]]
if args.repeats:
    spec["repeats"] = args.repeats
fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL:", msg, flush=True)


def strays():
    out = subprocess.run("ps -eo pid,args | grep -E '[g]z sim|[r]uby.*gz|[p]arameter_bridge|[n]av2_|[m]ission.py|[r]ecorder.py'",
                         shell=True, capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l.strip()]


if not args.skip_selftests:
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_campaign.py", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                       capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": "src",
                                                            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:], flush=True)
    if r.returncode != 0:
        fail("campaign self-tests failed:\n" + r.stdout[-1500:])

before = strays()
if before:
    print(f"note: {len(before)} simulator/stack process(es) already running before the campaign:\n" + "\n".join(before[:5]), flush=True)
out = ROOT / "outputs" / "campaigns" / f"{spec['name']}-{time.strftime('%Y%m%d-%H%M%S')}"
t0 = time.time()
table = run_campaign(spec, out)
wall = time.time() - t0

if len(table["runs"]) != spec["repeats"]:
    fail(f"table has {len(table['runs'])} rows for {spec['repeats']} planned runs")
problems = audit(table, out)
for p in problems:
    fail(f"audit: {p}")
mission = json.loads(Path(spec["mission"]).read_text())
rep = spread_report(table, mission)
(out / "spread.json").write_text(json.dumps({k: v for k, v in rep.items() if k != "markdown"}, indent=1) + "\n")
(out / "spread.md").write_text(rep["markdown"])
after = [l for l in strays() if l not in before]
if after:
    fail(f"{len(after)} stray process(es) left behind:\n" + "\n".join(after[:5]))

s = table["summary"]
print(rep["markdown"])
print(f"check-campaign: {s['passed']}/{s['planned']} passed ({s['failed']} failed, {s['failed_start']} failed starts, "
      f"{s['aborted']} aborted); wall {wall:.0f} s; folder {out}")
if fails:
    print(f"check-campaign: {len(fails)} failure(s)")
    sys.exit(1)
print("check-campaign: ok")
