#!/usr/bin/env python3
"""check-plugin-swap (ticket 32): the own planner replaces Smac by configuration only, and the head-to-head table on the development benchmark.

Checks (exit nonzero otherwise): (1) config/stack_risk_planner.yaml touches only planner_server.GridBased and names a plugin registered by
risk_planner_plugin.xml that differs from the baseline's; (2) the own benchmark folder and the baseline folder cover the same worlds and repeats
and ran the same driver (same tables schema); (3) every own run's launch log shows the risk-aware planner loading, and no baseline run's does.
The table (median and worst time ratio against the 1.2 limit, pass counts, clearance) is written next to the own folder as head_to_head.md/json.
usage: check_plugin_swap.py --own outputs/benchmarks/dev-risk-... [--baseline outputs/benchmarks/dev-20261123-213023]
"""
import argparse, json, sys, xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_h2h.compare import compare, config_swap_problems, markdown  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--own", required=True)
ap.add_argument("--baseline", default=str(ROOT / "outputs/benchmarks/dev-20261123-213023"))
ap.add_argument("--stack-config", default=str(ROOT / "ros2_ws/src/patrol_sim/config/stack_risk_planner.yaml"))
ap.add_argument("--plugin-xml", default=str(ROOT / "ros2_ws/src/patrol_risk_planner/risk_planner_plugin.xml"))
ap.add_argument("--name", default="risk-aware planner")
ap.add_argument("--marker", default="risk-aware planner, clearance weight", help="line that proves the own plugin loaded")
args = ap.parse_args()
own, base = Path(args.own), Path(args.baseline)
problems = []
base_cfg = yaml.safe_load((ROOT / "ros2_ws/src/patrol_sim/config/nav2_patrol.yaml").read_text())
override = yaml.safe_load(Path(args.stack_config).read_text())
registered = {c.get("name") for c in ET.parse(args.plugin_xml).getroot().iter("class")}
problems += config_swap_problems(base_cfg, override, registered)
bt, ot = json.loads((base / "table.json").read_text()), json.loads((own / "table.json").read_text())
if bt["total"]["repeats"] != ot["total"]["repeats"]:
    problems.append(f"repeats differ: baseline {bt['total']['repeats']}, own {ot['total']['repeats']}")
if bt["total"]["seeds"] != ot["total"]["seeds"]:
    problems.append(f"world seeds differ: baseline {bt['total']['seeds']}, own {ot['total']['seeds']}")
cmp = compare(bt, ot)
problems += cmp["problems"]


def never_started(log):
    """A failed start (the simulator side never came up) never configures the planner; it is reported in the table, not here."""
    try:
        return json.loads((log.parent / "stack_log.json").read_text()).get("result") in ("startup_timeout", "nav2_startup_failed")
    except (OSError, ValueError):
        return False


def has_marker(folder):
    logs = [l for l in Path(folder).glob("gen_s*/run-*/launch.log") if not never_started(l)]
    return [l for l in logs if args.marker in l.read_text(errors="replace")], logs


for label, folder, want in (("own", own, True), ("baseline", base, False)):
    hit, logs = has_marker(folder)
    if not logs:
        problems.append(f"{label}: no launch logs under {folder}")
    elif want and len(hit) != len(logs):
        problems.append(f"{label}: {len(logs) - len(hit)} of {len(logs)} runs have no '{args.marker}' line (the plugin did not load)")
    elif not want and hit:
        problems.append(f"{label}: {len(hit)} runs show the own planner loading")
(own / "head_to_head.json").write_text(json.dumps(cmp, indent=1) + "\n")
(own / "head_to_head.md").write_text(markdown(cmp, args.name))
print(markdown(cmp, args.name))
for p in problems:
    print("FAIL:", p)
if problems:
    print(f"check-plugin-swap: {len(problems)} failure(s)")
    sys.exit(1)
print("check-plugin-swap: ok")
