#!/usr/bin/env python3
"""check-controller-giveups (ticket 49, seam 1): how often does the controller give up in a check-mapping folder?

For every rep<k>/gen_s<seed>/launch.log of the folder it counts "Controller patience exceeded" (a give-up: the goal is aborted) and
"RegulatedPurePursuitController detected collision ahead!" (the warning that precedes it).
Usage: python3 tools/check_controller_giveups.py [mapping_folder]. Default folder: the newest in outputs/mapping/.
Exit 0 if no run has a give-up; 1 otherwise; 2 on missing inputs.
"""
import json, math, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from patrol_eval.core import _gap, _rect  # noqa: E402

HALF_LENGTH, HALF_WIDTH = 0.5, 0.39   # the body, as in nav2_patrol.yaml footprint and the evaluator

ROOT = Path(__file__).resolve().parent.parent
GIVEUP = "Controller patience exceeded"
WARN = "RegulatedPurePursuitController detected collision ahead!"


def _first_warning_time(text):
    m = re.search(r"\[(\d+\.\d+)\] \[controller_server\]: " + re.escape(WARN), text)
    return float(m.group(1)) if m else None


def _true_pose_at(run_record, wall):
    """(x, y, yaw) of patrol_bot in the world frame at the unix time wall (nearest recorded row)."""
    best, w0 = None, None
    with open(run_record) as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") == "header":
                w0 = r["wall_start"]
            elif r.get("type") == "pose" and "patrol_bot" in r["poses"]:
                d = abs(w0 + r["wall"] - wall)
                if best is None or d < best[0]:
                    best = (d, r["poses"]["patrol_bot"])
    x, y, _, qx, qy, qz, qw = best[1]
    return x, y, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def _obstacle_rects(world_sdf):
    """Oriented rectangles of every box collision in the world file (model pose x y z roll pitch yaw, box size)."""
    rects = []
    for m in re.finditer(r"<model name=\"[^\"]*\">(.*?)</model>", Path(world_sdf).read_text(), re.S):
        pose = re.search(r"<pose>([^<]+)</pose>", m.group(1))
        box = re.search(r"<box>\s*<size>([^<]+)</size>", m.group(1))
        if pose and box:
            p = [float(v) for v in pose.group(1).split()]
            s = [float(v) for v in box.group(1).split()]
            rects.append(_rect(p[0], p[1], p[5], s[0] / 2, s[1] / 2))
    return rects


def report(folder):
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    rows = []
    for log in sorted(folder.glob("rep*/gen_s*/launch.log")):
        text = log.read_text(errors="replace")
        repeat, seed = int(log.parts[-3][3:]), int(log.parts[-2][5:])
        row = {"repeat": repeat, "seed": seed, "giveups": text.count(GIVEUP), "collision_ahead": text.count(WARN),
               "first_event_xy": None, "first_event_gap_m": None,
               "missed_rooms": summary.get("runs", {}).get(f"{seed}.{repeat}", {}).get("missed_waypoints", [])}
        t0 = _first_warning_time(text)
        if t0 is not None and (log.parent / "run_record.jsonl").exists():
            x, y, yaw = _true_pose_at(log.parent / "run_record.jsonl", t0)
            row["first_event_xy"] = [round(x, 2), round(y, 2)]
            if (log.parent / "world.sdf").exists():
                body = _rect(x, y, yaw, HALF_LENGTH, HALF_WIDTH)
                row["first_event_gap_m"] = round(min(_gap(body, r) for r in _obstacle_rects(log.parent / "world.sdf")), 3)
        rows.append(row)
    rows.sort(key=lambda r: (r["seed"], r["repeat"]))
    return rows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        folder = Path(argv[0])
    else:
        folders = sorted((ROOT / "outputs" / "mapping").glob("2*"))
        if not folders:
            print("no folder in outputs/mapping", file=sys.stderr)
            return 2
        folder = folders[-1]
    rows = report(folder)
    if not rows:
        print(f"no rep*/gen_s*/launch.log in {folder}", file=sys.stderr)
        return 2
    for r in rows:
        where = "" if r["first_event_xy"] is None else f", first warning at true {tuple(r['first_event_xy'])} gap {r['first_event_gap_m']} m"
        print(f"seed {r['seed']} repeat {r['repeat']}: give-ups {r['giveups']}, collision-ahead warnings {r['collision_ahead']}{where}"
              f"{', MISSED ROOMS ' + str(r['missed_rooms']) if r['missed_rooms'] else ''}")
    bad = [r for r in rows if r["giveups"]]
    print(f"check-controller-giveups: {len(bad)} of {len(rows)} runs have a give-up ({folder})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
