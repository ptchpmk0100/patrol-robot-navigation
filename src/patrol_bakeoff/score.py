"""Score a candidate trajectory against simulator ground truth (patrol_eval.localization's evo wrapper does the ATE)."""
import json
import math
from pathlib import Path

import numpy as np

from patrol_eval.localization import _evo

from .geometry import T_BASE_LIDAR, mat_to_tum_row, pose_to_mat, read_tum

GT_RATE_HZ = 50.0


def read_truth_poses(record_path, name):
    """Ground-truth world poses of model `name` from a run record: [(t_s, 4x4)], thinned to GT_RATE_HZ."""
    out, last = [], -1e9
    with open(record_path) as f:
        for line in f:
            if '"type":"pose"' not in line[:20]:
                continue
            r = json.loads(line)
            p = r["poses"].get(name)
            if p and r["t"] - last >= 1.0 / GT_RATE_HZ - 1e-9:
                out.append((r["t"], pose_to_mat(*p)))
                last = r["t"]
    return out


def _nearest(truth, t):
    ts = np.fromiter((x[0] for x in truth), dtype=float, count=len(truth))
    return truth[int(np.argmin(np.abs(ts - t)))][1]


def place_in_world(lidar_traj, truth):
    """Candidate trajectory (LiDAR frame, relative to its first scan) -> base_link poses in the world frame, placed by the ground-truth pose of
    the first scan only. This is the only use of ground truth by the placement; the rest of the trajectory is the candidate's own."""
    T0 = _nearest(truth, lidar_traj[0][0]) @ T_BASE_LIDAR
    inv_bl = np.linalg.inv(T_BASE_LIDAR)
    return [(t, T0 @ T @ inv_bl) for t, T in lidar_traj]


def score_trajectory(traj_path, record_path, robot_name, recording_meta, work_dir, evo_bin_dir, t_max_diff=0.05):
    """ATE of the candidate trajectory (3D, no alignment beyond the first pose), coverage of the recording time, and the end position error."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    lidar = read_tum(traj_path)
    if not lidar:
        return {"error": "empty trajectory"}
    truth = read_truth_poses(record_path, robot_name)
    if not truth:
        return {"error": "no ground truth rows"}
    est = place_in_world(lidar, truth)
    t_lo, t_hi = est[0][0], est[-1][0]
    with open(work / "est.tum", "w") as f:
        f.writelines(mat_to_tum_row(t, T) for t, T in est)
    with open(work / "gt.tum", "w") as f:
        f.writelines(mat_to_tum_row(t, T) for t, T in truth if t_lo - 0.2 <= t <= t_hi + 0.2)
    if not math.isfinite(sum(float(T[:3, 3].sum()) for _, T in est)):
        return {"error": "non-finite trajectory"}
    stats = _evo(evo_bin_dir, "evo_ape", ["tum", "gt.tum", "est.tum", "--t_max_diff", str(t_max_diff)], work)
    span = (recording_meta["last_t_ns"] - recording_meta["first_t_ns"]) * 1e-9
    end_truth = _nearest(truth, t_hi)
    return {"ate_rmse": stats["rmse"], "ate_mean": stats["mean"], "ate_max": stats["max"], "poses": len(est),
            "coverage": (t_hi - t_lo) / span if span > 0 else 0.0,
            "end_error_m": float(np.linalg.norm(est[-1][1][:3, 3] - end_truth[:3, 3]))}
