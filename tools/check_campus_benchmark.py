#!/usr/bin/env python3
"""Campus benchmark (ticket 45): every route in every variant, repeated, scored by the shared evaluator.

Fails on any collision, hang or dropped run (see patrol_worlds.campus_variants.classify).
A run that raises is recorded as dropped; the benchmark goes on and still fails.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import check_campus_route as route  # noqa: E402
from patrol_eval.core import evaluate  # noqa: E402
from patrol_worlds import campus, campus_nav, campus_variants  # noqa: E402

REPEATS = 2


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def run_one(variant, name, run_dir):
    layout, models, movers = campus_variants.build(route.start_layout(name), variant)
    points = campus_nav.route_points(layout, name)
    movers_path = run_dir / "movers.json"
    scenario = {"world": layout["name"], "movers": movers, "blocks": []} if movers else None
    succeeded, detail, _probe, record = route.drive(
        run_dir, layout, points[1:], campus_nav.static_grid(layout), probe_keepout=False,
        extra_models=models, scenario=scenario, scenario_out=movers_path)
    result = evaluate(campus_variants.evaluation_spec(layout, name), run_dir / "run_record.jsonl")
    report = _read_json(movers_path)
    invalid = campus_nav.record_problems(points[0], record)
    problem = campus_variants.variant_problem(variant, name, launch_log=(run_dir / "launch.log").read_text(errors="replace"),
                                              movers=report)
    invalid += [problem] if problem else []
    outcome = campus_variants.classify(result, finished=succeeded, valid=not invalid)
    return {"outcome": outcome, "reasons": result["reasons"] + invalid, "collided_with": result["collided_with"],
            "met_walker": campus_variants.met_walker(name, report) if movers else None,
            "mission_time_s": result["mission_time"], "detail": detail}


def table(rows) -> str:
    """Markdown summary: one line per variant and route."""
    lines = ["| Variant | Route | Runs | ok | collision | hang | dropped | Met walker | Mission time (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key in sorted({(r["variant"], r["route"]) for r in rows}):
        group = [r for r in rows if (r["variant"], r["route"]) == key]
        counts = [sum(r["outcome"] == o for r in group) for o in ("ok", "collision", "hang", "dropped")]
        times = ", ".join(f'{r["mission_time_s"]:.0f}' for r in group if r.get("mission_time_s") is not None) or "-"
        met = sum(bool(r.get("met_walker")) for r in group) if key[0] == "pedestrians" else "-"
        lines.append(f"| {key[0]} | {key[1]} | {len(group)} | " + " | ".join(map(str, counts)) + f" | {met} | {times} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-root", type=Path,
                        default=ROOT / "outputs/campus" / f'benchmark-{time.strftime("%Y%m%d-%H%M%S")}')
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--variant", choices=campus_variants.VARIANTS, action="append", help="default: all")
    args = parser.parse_args()
    route.prepare_environment(args.run_root)
    # Pedestrians first: it is the variant most likely to expose a harness fault.
    variants = args.variant or sorted(campus_variants.VARIANTS, key=lambda v: v != "pedestrians")

    rows = []
    for variant in variants:
        for name in sorted(campus_nav.ROUTES):
            for repeat in range(1, args.repeats + 1):
                run_dir = args.run_root / variant / name / f"repeat{repeat}"
                try:
                    row = run_one(variant, name, run_dir)
                except Exception as exc:  # any harness failure is a dropped run, never a silent skip
                    row = {"outcome": "dropped", "detail": f"{type(exc).__name__}: {exc}"}
                rows.append({"variant": variant, "route": name, "repeat": repeat, **row})
                print("check-campus-benchmark: " + json.dumps(rows[-1], sort_keys=True), flush=True)
                (args.run_root / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
                (args.run_root / "table.md").write_text(table(rows))

    expected = len(variants) * len(campus_nav.ROUTES) * args.repeats
    bad = [r for r in rows if r["outcome"] != "ok"]
    partial = args.variant is not None or args.repeats < REPEATS
    unmet = [name for name in sorted(campus_nav.ROUTES) if "pedestrians" in variants
             and not any(r.get("met_walker") for r in rows if r["variant"] == "pedestrians" and r["route"] == name)]
    if unmet:
        print("FAIL: no pedestrian was ever met on: " + ", ".join(unmet))
    print(table(rows))
    verdict = "FAIL" if bad or unmet or len(rows) != expected else ("partial, not a pass" if partial else "ok")
    print(f"check-campus-benchmark: {verdict}: {len(rows) - len(bad)} of {expected} runs ok; folder {args.run_root}")
    return 0 if verdict == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
