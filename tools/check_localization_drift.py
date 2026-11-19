#!/usr/bin/env python3
"""check-localization-drift (ticket 47, seam 1): in a finished check-mapping folder, how far was the pose Nav2 planned from away from the true pose?

Reads only files check-mapping already wrote: for every outputs/mapping/<time>/rep<k>/gen_s<seed>/ it takes the map-frame positions printed in
launch.log (bt_navigator "Begin navigating from current location (x, y)" and planner_server "failed to plan from (x, y)"), finds the true
pose of the robot at the same wall-clock moment in run_record.jsonl (header wall_start + row wall), expresses it in the start frame (minus
spec start_pose) and prints the distance between the two. A repeat fails if any sample is farther than --threshold-m (default 0.50 m).
Also prints, per repeat, the first sample over the threshold and whether it came before the first "failed to plan".
Catches: a stack that is mislocalised (when it starts and by how much). Misses: why (SLAM, odometry, the scan layer). No simulator is run.
Usage: python3 tools/check_localization_drift.py [mapping_folder] [--threshold-m 0.5]. Default folder: the newest in outputs/mapping/.
The 0.5 m default was picked after the fact from outputs/mapping/20261119-105823 (12 repeats): every healthy repeat stayed at or below 0.34 m, the
two repeats with "no valid path" reached 1.35 m and 3.51 m. One folder is thin evidence; revisit when more runs exist.
Exit 0 only if every repeat stays within the threshold; 1 otherwise; 2 on missing inputs.
"""
import argparse, json, math, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEGIN = re.compile(r"\[(\d+\.\d+)\] \[bt_navigator\]: Begin navigating from current location \(([-\d.]+), ([-\d.]+)\)")
FAILED = re.compile(r"\[(\d+\.\d+)\] \[planner_server\]: .*failed to plan from \(([-\d.]+), ([-\d.]+)\)")


def true_poses(record: Path):
    """[(abs_wall_s, x, y, yaw)] of the robot from the run record, world frame (header wall_start + row wall)."""
    with open(record) as f:
        header = json.loads(f.readline())
        w0 = header["wall_start"]
        rows = []
        for line in f:
            if line.startswith('{"type":"pose"'):
                r = json.loads(line)
                p = r["poses"].get("patrol_bot")
                if p:
                    qx, qy, qz, qw = p[3:7]
                    rows.append((w0 + r["wall"], p[0], p[1], math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))))
    rows.sort()
    return rows


def nearest(rows, t):
    lo, hi = 0, len(rows) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if rows[mid][0] < t:
            lo = mid + 1
        else:
            hi = mid
    cands = rows[max(lo - 1, 0): lo + 1]
    return min(cands, key=lambda r: abs(r[0] - t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--threshold-m", type=float, default=0.50)
    ap.add_argument("--series", action="store_true", help="print every sample (seconds into the run : offset in m)")
    a = ap.parse_args()
    base = Path(a.folder) if a.folder else (sorted((ROOT / "outputs" / "mapping").glob("2*"))[-1] if (ROOT / "outputs" / "mapping").exists() else None)
    runs = sorted(base.glob("rep*/gen_s*")) if base else []
    if not runs:
        print("check-localization-drift: no rep*/gen_s* folders found", file=sys.stderr)
        return 2
    fails = []
    for d in runs:
        need = [d / "launch.log", d / "run_record.jsonl", d / "mission.json"]
        if not all(p.exists() for p in need):
            print(f"{d.relative_to(base)}: missing {[p.name for p in need if not p.exists()]}", file=sys.stderr)
            return 2
        sx, sy = json.loads((d / "mission.json").read_text())["start_pose"][:2]
        rows = true_poses(d / "run_record.jsonl")
        samples = []     # (abs_time, kind, x, y)
        for line in (d / "launch.log").read_text(errors="replace").splitlines():
            for kind, rx in (("begin", BEGIN), ("failed", FAILED)):
                m = rx.search(line)
                if m:
                    samples.append((float(m.group(1)), kind, float(m.group(2)), float(m.group(3))))
        samples.sort()
        offs = []
        for t, kind, x, y in samples:
            _, tx, ty, _ = nearest(rows, t)
            offs.append((t, kind, math.hypot(x - (tx - sx), y - (ty - sy))))
        worst = max((o for _, _, o in offs), default=0.0)
        over = next(((t, k, o) for t, k, o in offs if o > a.threshold_m), None)
        first_fail = next((t for t, k, _ in offs if k == "failed"), None)
        tag = d.relative_to(base)
        line = f"{tag}: {len(offs)} samples, worst offset {worst:.2f} m"
        if over:
            when = "before" if first_fail is None or over[0] < first_fail else "at or after"
            line += f"; first over {a.threshold_m} m: {over[1]} sample {over[0] - samples[0][0]:.0f} s into the run, {over[2]:.2f} m ({when} the first failed plan)"
        if a.series:
            line += "\n    " + " ".join(f"{t - samples[0][0]:.0f}s:{o:.2f}" for t, _, o in offs)
        line += f"; failed plans: {sum(k == 'failed' for _, k, _ in offs)}"
        print(line)
        if over:
            fails.append(str(tag))
    if fails:
        print(f"check-localization-drift: FAIL {len(fails)} of {len(runs)} repeats drifted past {a.threshold_m} m: {', '.join(fails)}")
        return 1
    print(f"check-localization-drift: ok ({len(runs)} repeats within {a.threshold_m} m)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
