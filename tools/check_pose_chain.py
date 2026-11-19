#!/usr/bin/env python3
"""check-pose-chain (ticket 47, seam 2): in a check-mapping folder with pose_log.jsonl, which link of the transform chain caused the jump?

For every outputs/mapping/<time>/rep<k>/gen_s<seed>/ it joins pose_log.jsonl (stack side: map -> odom, odom -> base_link, map -> base_link, raw wheel
/odom) to the true pose in run_record.jsonl by unix time (header wall_start + row wall) and expresses the truth in the start frame. The map frame and the
odom frame both start at the robot's start pose, so an ideal chain has map -> odom = identity and odom -> base_link = the true pose.
  total error     = distance(map_base xy, true xy)               what the planner believes against the truth
  odometry error  = distance(odom_base xy, true xy)              the EKF odometry alone
  wheel error     = distance(raw wheel odom xy, true xy)         the wheel odometry alone (before the EKF)
  SLAM shift      = |map_odom xy|                                what slam_toolbox added on top of the odometry
For each repeat it prints the largest total error, the first time it passes --threshold-m, the three other quantities at that time, how much each of
them changed in the --window-s seconds before it, and which link moved most (SLAM correction or odometry). A repeat fails if the total error ever passes
the threshold. Catches: the link that jumps and when. Misses: why it did (scan matcher, wheel slip, a collision).
Usage: python3 tools/check_pose_chain.py [mapping_folder] [--threshold-m 0.5] [--window-s 30]. Default folder: the newest in outputs/mapping/.
Exit 0 if every repeat stays within the threshold; 1 otherwise; 2 on missing inputs (also when no repeat has a pose_log.jsonl).
"""
import argparse, bisect, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_truth(path):
    with open(path) as f:
        w0 = json.loads(f.readline())["wall_start"]
        rows = []
        for line in f:
            if line.startswith('{"type":"pose"'):
                r = json.loads(line)
                p = r["poses"].get("patrol_bot")
                if p:
                    rows.append((w0 + r["wall"], p[0], p[1]))
    rows.sort()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--threshold-m", type=float, default=0.50)
    ap.add_argument("--window-s", type=float, default=30.0)
    a = ap.parse_args()
    mdir = ROOT / "outputs" / "mapping"
    base = Path(a.folder) if a.folder else (sorted(mdir.glob("2*"))[-1] if mdir.exists() else None)
    runs = sorted(base.glob("rep*/gen_s*")) if base else []
    if not runs or not any((r / "pose_log.jsonl").exists() for r in runs):
        print("check-pose-chain: no rep*/gen_s* folder with pose_log.jsonl", file=sys.stderr)
        return 2
    fails = []
    for d in runs:
        tag = d.relative_to(base)
        if not (d / "pose_log.jsonl").exists():
            print(f"{tag}: no pose_log.jsonl (run before the logger existed)")
            continue
        sx, sy = json.loads((d / "mission.json").read_text())["start_pose"][:2]
        truth = load_truth(d / "run_record.jsonl")
        tt = [r[0] for r in truth]
        series = []          # (seconds into the run, total, odometry, wheel, slam shift, true x)
        t_first = None
        for line in (d / "pose_log.jsonl").read_text().splitlines():
            r = json.loads(line)
            if not (r["map_base"] and r["odom_base"]):
                continue
            i = min(bisect.bisect_left(tt, r["wall"]), len(truth) - 1)
            _, tx, ty = truth[i]
            tx, ty = tx - sx, ty - sy
            t_first = r["wall"] if t_first is None else t_first
            wheel = math.hypot(r["wheel"][0] - tx, r["wheel"][1] - ty) if r["wheel"] else float("nan")
            slam = math.hypot(*r["map_odom"][:2]) if r["map_odom"] else float("nan")
            series.append((r["wall"] - t_first, math.hypot(r["map_base"][0] - tx, r["map_base"][1] - ty),
                           math.hypot(r["odom_base"][0] - tx, r["odom_base"][1] - ty), wheel, slam, tx))
        if not series:
            print(f"{tag}: pose_log.jsonl has no row with the chain available")
            continue
        worst = max(s[1] for s in series)
        over = next((k for k, s in enumerate(series) if s[1] > a.threshold_m), None)
        line = f"{tag}: {len(series)} rows, largest total error {worst:.2f} m, largest odometry error {max(s[2] for s in series):.2f} m, largest SLAM shift {max(s[4] for s in series):.2f} m"
        if over is not None:
            t, tot, odo, wh, sl, tx = series[over]
            prev = next((s for s in series if s[0] >= t - a.window_s), series[0])
            d_odo, d_slam = odo - prev[2], sl - prev[4]
            moved = "SLAM correction (map -> odom)" if abs(d_slam) > abs(d_odo) else "odometry (odom -> base_link)"
            line += (f"\n    first over {a.threshold_m} m at {t:.0f} s, robot x {tx:.1f} m: total {tot:.2f}, odometry {odo:.2f}, wheel {wh:.2f}, SLAM shift {sl:.2f}"
                     f"\n    in the {a.window_s:.0f} s before: odometry error changed {d_odo:+.2f} m, SLAM shift changed {d_slam:+.2f} m -> the larger move is the {moved}")
            fails.append(str(tag))
        print(line)
    if fails:
        print(f"check-pose-chain: FAIL {len(fails)} of {len(runs)} repeats passed {a.threshold_m} m: {', '.join(fails)}")
        return 1
    print(f"check-pose-chain: ok ({len(runs)} repeats within {a.threshold_m} m)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
