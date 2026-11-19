"""Map scoring (ticket 19): how well does a saved occupancy map (PGM + YAML) match the true world?

Both grids are compared in the world frame, at the resolution of the true grid, with a position tolerance `tol_m` (0.15 m = 3 cells of the true grid; SLAM maps of 25 m worlds drift by 0.05 to 0.15 m in the far rooms):
  precision = share of the map's occupied cells that lie within tol_m of a true occupied cell,
  recall    = share of the true *surface* cells that lie within tol_m of a map occupied cell, where the true surface is the
              set of true occupied cells next to a true free cell that the robot can reach (the part a LiDAR can see from
              places the robot can go; the inside of a thick wall or the far side of a closed room is not asked for),
  overlap   = F1 of precision and recall (the number compared with the threshold).
The true world is the mission spec's obstacle list, rasterised here; nothing from the mapper or the generator is used.
"""
import math
from collections import deque
from pathlib import Path

import numpy as np

TRUE_RES = 0.05


def read_map(yaml_path):
    """Return (occupied bool grid with row 0 = largest y, origin (x, y), resolution) from a ROS map yaml."""
    cfg = {}
    for line in Path(yaml_path).read_text().splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            cfg[k.strip()] = v.strip()
    res = float(cfg["resolution"])
    origin = tuple(float(v) for v in cfg["origin"].strip("[]").split(",")[:2])
    data = (Path(yaml_path).parent / cfg["image"]).read_bytes()
    parts = data.split(b"\n", 3)
    assert parts[0] == b"P5", "only binary PGM maps are supported"
    w, h = map(int, parts[1].split())
    px = np.frombuffer(parts[3], dtype=np.uint8)[: w * h].reshape(h, w)
    occupied_thresh, negate = float(cfg.get("occupied_thresh", 0.65)), int(cfg.get("negate", 0))
    p = (px / 255.0) if negate else (255 - px) / 255.0
    return p > occupied_thresh, origin, res


def _true_grid(spec, origin, size):
    w, h = size
    xs = origin[0] + (np.arange(w) + 0.5) * TRUE_RES
    ys = origin[1] + (h - 1 - np.arange(h) + 0.5) * TRUE_RES
    occ = np.zeros((h, w), dtype=bool)
    for o in spec["obstacles"]:
        occ |= (np.abs(xs - o["pose"][0]) <= o["size"][0] / 2)[None, :] & (np.abs(ys - o["pose"][1]) <= o["size"][1] / 2)[:, None]
    return occ


def _dilate(a, r):
    h, w = a.shape
    out = a.copy()
    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            if di * di + dj * dj <= r * r and (di or dj):
                sj0, sj1 = max(0, dj), h + min(0, dj)
                si0, si1 = max(0, di), w + min(0, di)
                out[sj0:sj1, si0:si1] |= a[sj0 - dj:sj1 - dj, si0 - di:si1 - di]
    return out


def _grow_through(seed, free, steps):
    """Grow `seed` by `steps` cells (8-neighbourhood) but only through cells where `free` is True (so not through walls)."""
    cur = seed.copy()
    h, w = cur.shape
    for _ in range(steps):
        nxt = cur.copy()
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                if di or dj:
                    sj0, sj1 = max(0, dj), h + min(0, dj)
                    si0, si1 = max(0, di), w + min(0, di)
                    nxt[sj0:sj1, si0:si1] |= cur[sj0 - dj:sj1 - dj, si0 - di:si1 - di]
        nxt &= free
        if (nxt == cur).all():
            break
        cur = nxt
    return cur


def _reachable(occ, origin, start, robot_r):
    h, w = occ.shape
    blocked = _dilate(occ, math.ceil(robot_r / TRUE_RES))
    cell = lambda p: (int((p[0] - origin[0]) / TRUE_RES), h - 1 - int((p[1] - origin[1]) / TRUE_RES))     # noqa: E731
    s = cell(start)
    seen = np.zeros_like(occ)
    if blocked[s[1], s[0]]:
        return seen
    seen[s[1], s[0]] = True
    q = deque([s])
    while q:
        i, j = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < w and 0 <= nj < h and not seen[nj, ni] and not blocked[nj, ni]:
                seen[nj, ni] = True
                q.append((ni, nj))
    return seen


def score_map(spec, map_yaml, map_offset=(0.0, 0.0), tol_m=0.15, robot_r=0.55, lidar_reach_m=0.35):
    """Score a saved map against the true world of `spec`. `map_offset` is the world position of the map frame's origin
    (the mapper's map frame starts at the robot's start pose). Returns a dict with precision, recall and overlap."""
    occ_map, (mx, my), mres = read_map(map_yaml)
    mh, mw = occ_map.shape
    # true grid over the union of the map extent and the world, in world coordinates, at TRUE_RES
    wx0, wy0 = mx + map_offset[0], my + map_offset[1]
    xs = [v for o in spec["obstacles"] for v in (o["pose"][0] - o["size"][0] / 2, o["pose"][0] + o["size"][0] / 2)]
    ys = [v for o in spec["obstacles"] for v in (o["pose"][1] - o["size"][1] / 2, o["pose"][1] + o["size"][1] / 2)]
    x0 = math.floor(min(min(xs), wx0) / TRUE_RES) * TRUE_RES - 0.5
    y0 = math.floor(min(min(ys), wy0) / TRUE_RES) * TRUE_RES - 0.5
    x1 = max(max(xs), wx0 + mw * mres) + 0.5
    y1 = max(max(ys), wy0 + mh * mres) + 0.5
    size = (math.ceil((x1 - x0) / TRUE_RES), math.ceil((y1 - y0) / TRUE_RES))
    origin = (x0, y0)
    true_occ = _true_grid(spec, origin, size)
    H, W = true_occ.shape
    # map occupied cells -> world cells at TRUE_RES
    mj, mi = np.nonzero(occ_map)
    wxs = wx0 + (mi + 0.5) * mres
    wys = wy0 + (mh - 1 - mj + 0.5) * mres
    ci = np.clip(((wxs - x0) / TRUE_RES).astype(int), 0, W - 1)
    cj = np.clip(H - 1 - ((wys - y0) / TRUE_RES).astype(int), 0, H - 1)
    map_occ = np.zeros_like(true_occ)
    map_occ[cj, ci] = True
    r = max(1, round(tol_m / TRUE_RES))
    near_true = _dilate(true_occ, r)
    near_map = _dilate(map_occ, r)
    reach = _reachable(true_occ, origin, spec["start_pose"][:2], robot_r)
    # true surface = true occupied cells touching free space that the LiDAR can see from a place the robot can go: free cells
    # within robot_r + lidar_reach_m of the reachable robot centres (walls seen only from the other side do not count)
    visible_free = _grow_through(reach, ~true_occ, math.ceil((robot_r + lidar_reach_m) / TRUE_RES))
    surface = true_occ & _dilate(visible_free, 1)
    n_map, n_surf = int(map_occ.sum()), int(surface.sum())
    precision = float((map_occ & near_true).sum()) / n_map if n_map else 0.0
    recall = float((surface & near_map).sum()) / n_surf if n_surf else 0.0
    overlap = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {"precision": precision, "recall": recall, "overlap": overlap, "map_occupied_cells": n_map,
           "true_surface_cells": n_surf, "tolerance_m": tol_m}
    if tol_m != 0.10:                         # the stricter figure stays visible next to the one that is judged
        out["overlap_at_0.10m"] = score_map(spec, map_yaml, map_offset, 0.10, robot_r, lidar_reach_m)["overlap"]
    return out


def seed_verdict(overlaps, threshold):
    """(median overlap, passes): the maps of one seed pass when their median overlap reaches the threshold. SLAM output varies from run to
    run, so one map per seed is a coin flip near the threshold; an empty list never passes."""
    if not overlaps:
        return 0.0, False
    xs = sorted(overlaps)
    n = len(xs)
    median = xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
    return median, median >= threshold
