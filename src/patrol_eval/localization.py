"""Localization error (ticket 20): the stack's pose estimate against the simulator's ground truth.

Inputs: the run record (ground truth, world frame), the stack's estimate log (estimate.jsonl, map frame; see
scripts/estimate_logger.py) and the world position of the map frame's origin (the saved map is in the robot's start frame).
Output: ATE and RPE from the evo command-line tools (evo_ape, evo_rpe on TUM files written next to the report), and
NEES and NIS computed here.
  NEES = e' P^-1 e, e = estimate - truth (x, y in the world frame), P = the stack's position covariance, 2 degrees of freedom.
  NIS  = v' S^-1 v for the correction the map matcher applied between two consecutive estimates: v = estimate_k minus the
         estimate k-1 carried forward with the odometry increment, S = P_k + P_(k-1). It uses only what the stack reports.
Bounds are two-sided chi-square limits for 2 degrees of freedom: 0.0506 and 7.378 (95 %). Each statistic reports the share of values
outside the bounds, above the upper bound (overconfident: the error or correction is larger than the stack says) and below the lower
bound (pessimistic: the stack says it is less sure than it is).
Limit of NIS: AMCL is a particle filter and publishes no innovation, so this NIS is a crude indicator. S sums two state covariances, which
is larger than a true innovation covariance, so the values are small (far below the lower bound); only "above the upper bound" is a
meaningful alarm (a correction much larger than the reported uncertainty), and that is what the check uses.
"""
import json, math, os, re, subprocess
from pathlib import Path

NEES_LO, NEES_HI = 0.0506, 7.378


def _yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def read_truth(record_path, name):
    out = []
    for line in Path(record_path).read_text().splitlines():
        if '"type":"pose"' in line[:20] or '"type": "pose"' in line[:20]:
            r = json.loads(line)
            p = r["poses"].get(name)
            if p:
                out.append((r["t"], p[0], p[1], _yaw(p[3:7]), p[3:7]))
    out.sort(key=lambda r: r[0])
    return out


def read_estimates(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def _solve2(a, b, c, d, x, y):
    det = a * d - b * c
    return None if abs(det) < 1e-18 else ((d * x - b * y) / det, (-c * x + a * y) / det)


def _quad(P, v):
    """v' P^-1 v for a 2x2 P = [xx, xy, yx, yy]; None if P is singular."""
    s = _solve2(P[0], P[1], P[2], P[3], v[0], v[1])
    return None if s is None else v[0] * s[0] + v[1] * s[1]


def _nearest(truth, ts, t):
    lo, hi = 0, len(ts)
    while lo < hi:
        mid = (lo + hi) // 2
        if ts[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    cands = [truth[i] for i in (lo - 1, lo) if 0 <= i < len(truth)]
    return min(cands, key=lambda r: abs(r[0] - t))


def consistency(truth, est, offset=(0.0, 0.0), max_dt=0.05):
    """NEES and NIS series and the share of each outside the bounds."""
    ts = [r[0] for r in truth]
    nees, nis, errs = [], [], []
    prev = None
    for e in est:
        g = _nearest(truth, ts, e["t"])
        if abs(g[0] - e["t"]) > max_dt:
            continue
        ex, ey = e["x"] + offset[0] - g[1], e["y"] + offset[1] - g[2]
        errs.append(math.hypot(ex, ey))
        cov = e["cov"]
        v = _quad([cov[0], cov[1], cov[3], cov[4]], (ex, ey))
        if v is not None:
            nees.append(v)
        if prev is not None and e.get("odom") and prev.get("odom"):
            po, co = prev["odom"], e["odom"]
            c, s = math.cos(-po[2]), math.sin(-po[2])
            dx, dy = co[0] - po[0], co[1] - po[1]
            d = (c * dx - s * dy, s * dx + c * dy)                  # odometry increment in the previous base frame
            cy, sy = math.cos(prev["yaw"]), math.sin(prev["yaw"])
            pred = (prev["x"] + cy * d[0] - sy * d[1], prev["y"] + sy * d[0] + cy * d[1])
            S = [cov[0] + prev["cov"][0], cov[1] + prev["cov"][1], cov[3] + prev["cov"][3], cov[4] + prev["cov"][4]]
            q = _quad(S, (e["x"] - pred[0], e["y"] - pred[1]))
            if q is not None:
                nis.append(q)
        prev = e
    share = lambda xs, lo, hi: (sum(not (lo <= x <= hi) for x in xs) / len(xs)) if xs else None      # noqa: E731
    above = lambda xs: (sum(x > NEES_HI for x in xs) / len(xs)) if xs else None                        # noqa: E731
    below = lambda xs: (sum(x < NEES_LO for x in xs) / len(xs)) if xs else None                        # noqa: E731
    stat = lambda xs: {"n": len(xs), "mean": sum(xs) / len(xs) if xs else None, "share_outside": share(xs, NEES_LO, NEES_HI),   # noqa: E731
                       "share_above": above(xs), "share_below": below(xs)}
    return {"n": len(errs), "position_error_m": {"mean": sum(errs) / len(errs) if errs else None, "max": max(errs) if errs else None},
            "nees": stat(nees), "nis": stat(nis)}


def write_tum(path, rows):
    with open(path, "w") as f:
        for t, x, y, qx, qy, qz, qw in rows:
            f.write(f"{t:.6f} {x:.6f} {y:.6f} 0.0 {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")


def _evo(bin_dir, tool, args, work):
    p = subprocess.run([str(Path(bin_dir) / tool), *args, "--no_warnings"], capture_output=True, text=True, cwd=work, timeout=300,
                       env={**os.environ, "HOME": os.environ.get("HOME", "/tmp")})
    stats = {}
    for line in p.stdout.splitlines():
        m = re.match(r"\s*(rmse|mean|median|std|min|max|sse)\s+([-0-9.eE+]+)", line)
        if m:
            stats[m.group(1)] = float(m.group(2))
    if p.returncode != 0 or "rmse" not in stats:
        raise RuntimeError(f"{tool} failed (exit {p.returncode}): {(p.stdout + p.stderr)[-400:]}")
    return stats


def report(record_path, robot_name, estimate_path, map_offset, work_dir, evo_bin_dir, t_max_diff=0.05, rpe_delta_m=1.0):
    """Full localization report; writes gt.tum and est.tum into work_dir and runs evo_ape and evo_rpe on them."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    truth = read_truth(record_path, robot_name)
    est = read_estimates(estimate_path)
    if not truth or not est:
        return {"error": "no ground truth rows" if not truth else "no estimate rows", "n": 0}
    ox, oy = map_offset
    write_tum(work / "gt.tum", [(t, x, y, q[0], q[1], q[2], q[3]) for t, x, y, _, q in truth])
    write_tum(work / "est.tum", [(e["t"], e["x"] + ox, e["y"] + oy, 0.0, 0.0, math.sin(e["yaw"] / 2), math.cos(e["yaw"] / 2)) for e in est])
    out = consistency(truth, est, map_offset, t_max_diff)
    out["ate"] = _evo(evo_bin_dir, "evo_ape", ["tum", "gt.tum", "est.tum", "--t_max_diff", str(t_max_diff)], work)
    out["rpe"] = _evo(evo_bin_dir, "evo_rpe", ["tum", "gt.tum", "est.tum", "--t_max_diff", str(t_max_diff), "-r", "trans_part",
                                               "-d", str(rpe_delta_m), "-u", "m", "--delta_tol", "0.3"], work)
    out["rpe_delta_m"] = rpe_delta_m
    return out
