#!/usr/bin/env python3
"""check-bakeoff-extra (ticket 29): kiss-slam and fast-lio2 each have a result in the harness or a recorded build failure with the error text
(acceptance/bakeoff_build_failures.json: {candidate: {command, error_text, date}}). Exits nonzero otherwise."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_bakeoff.extra import check_extra  # noqa: E402
from patrol_bakeoff.rule import load_rule  # noqa: E402

EXTRA = ["kiss-slam", "fast-lio2"]
rule = load_rule(ROOT)
problems, status = check_extra(ROOT, EXTRA, rule["seeds"])
for name in EXTRA:
    print(f"{name}: {status.get(name, 'MISSING')}")
for p in problems:
    print("FAIL:", p)
if problems:
    print(f"check-bakeoff-extra: {len(problems)} failure(s)")
    sys.exit(1)
print("check-bakeoff-extra: ok")
