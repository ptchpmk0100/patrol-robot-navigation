#!/usr/bin/env python3
"""Copy the parts of a baseline benchmark run that the head-to-head checks read into benchmarks/h2h_baseline/, so that they run from a clean checkout:
table.json, table.md and, per run, the planner server's own lines of launch.log (they show which planner plugin loaded).

usage: store_h2h_baseline.py outputs/benchmarks/dev-<time>
"""
import shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DST = ROOT / "benchmarks" / "h2h_baseline"
NODE_LINE = "] [planner_server]: "          # the node's own logger, not its costmap's

src = Path(sys.argv[1]).resolve()
logs = sorted(src.glob("gen_s*/run-*/launch.log"))
if not logs:
    sys.exit(f"store_h2h_baseline: no launch logs under {src}")
if DST.exists():
    shutil.rmtree(DST)
DST.mkdir(parents=True)
for name in ("table.json", "table.md"):
    shutil.copy(src / name, DST / name)
for log in logs:
    out = DST / log.relative_to(src)
    out.parent.mkdir(parents=True)
    out.write_text("".join(line for line in log.read_text(errors="replace").splitlines(keepends=True) if NODE_LINE in line))
(DST / "README.md").write_text(
    f"# Baseline of the head-to-head checks\n\n"
    f"Written by `tools/store_h2h_baseline.py` from the run `{src.name}` (Nav2 baseline, development worlds). `check-plugin-swap` and "
    f"`check-voronoi-patrol` compare against it. Each `launch.log` here is an excerpt: only the planner server's own lines of that run's log.\n")
print(f"stored {len(logs)} runs of {src.name} in {DST}")
