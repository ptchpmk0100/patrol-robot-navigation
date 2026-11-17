"""Run metrics beyond pass/fail (ticket 21), computed from the run record and the mission spec only.

- idle_fraction: share of the moving mission time (first 0.05 m of motion to the dock) in which the robot's speed, taken over 1 s windows
  of the ground-truth poses, is below 0.05 m/s. It includes the required inspection stops, so a mission with three 2 s inspections has
  at least 6 s of idleness.
- path_ratio: travelled path length divided by the shortest collision-free path dock -> checkpoints in order -> dock on the true
  grid (8-connected, obstacles grown by 0.35 m). 1.0 is perfect; detours and wobble raise it.
"""
import bisect, heapq, json, math
from pathlib import Path

import numpy as np

SPEED_EPS = 0.05
GRID_RES = 0.1
REF_RADIUS = 0.35


def _poses(record_path, name):
    out = []
    for line in Path(record_path).read_text().splitlines():
        if '"type":"pose"' in line[:20] or '"type": "pose"' in line[:20]:
            r = json.loads(line)
            p = r["poses"].get(name)
            if p:
                out.append((r["t"], p[0], p[1]))
    out.sort()
    return out


def idle_fraction(record_path, spec, dock_time=None, half_window_s=0.1):
    pts = _poses(record_path, spec["robot"]["name"])
    if len(pts) < 2:
        return None
    start = next((p[0] for p in pts if math.dist(pts[0][1:], p[1:]) >= 0.05), None)
    end = dock_time if dock_time is not None else pts[-1][0]
    if start is None or end <= start:
        return None
    ts = [p[0] for p in pts]
    idle = total = 0.0
    for i, p in enumerate(pts[:-1]):
        if not start <= p[0] <= end:
            continue
        a = bisect.bisect_left(ts, p[0] - half_window_s)
        b = min(len(pts) - 1, bisect.bisect_left(ts, p[0] + half_window_s))
        dt = ts[b] - ts[a]
        step = pts[i + 1][0] - p[0]
        total += step
        if dt > 0 and math.dist(pts[a][1:], pts[b][1:]) / dt < SPEED_EPS:
            idle += step
    return idle / total if total else None


def _grid(spec):
    xs = [v for o in spec["obstacles"] for v in (o["pose"][0] - o["size"][0] / 2, o["pose"][0] + o["size"][0] / 2)]
    ys = [v for o in spec["obstacles"] for v in (o["pose"][1] - o["size"][1] / 2, o["pose"][1] + o["size"][1] / 2)]
    for p in [spec["dock"]["position"]] + [c["position"] for c in spec["checkpoints"]]:
        xs.append(p[0]); ys.append(p[1])
    x0, y0 = min(xs) - 1.0, min(ys) - 1.0
    w, h = math.ceil((max(xs) + 1.0 - x0) / GRID_RES), math.ceil((max(ys) + 1.0 - y0) / GRID_RES)
    cx = x0 + (np.arange(w) + 0.5) * GRID_RES
    cy = y0 + (np.arange(h) + 0.5) * GRID_RES
    occ = np.zeros((h, w), dtype=bool)
    for o in spec["obstacles"]:
        occ |= (np.abs(cx - o["pose"][0]) <= o["size"][0] / 2)[None, :] & (np.abs(cy - o["pose"][1]) <= o["size"][1] / 2)[:, None]
    r = math.ceil(REF_RADIUS / GRID_RES)
    blocked = occ.copy()
    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            if di * di + dj * dj <= r * r and (di or dj):
                sj0, sj1, si0, si1 = max(0, dj), h + min(0, dj), max(0, di), w + min(0, di)
                blocked[sj0:sj1, si0:si1] |= occ[sj0 - dj:sj1 - dj, si0 - di:si1 - di]
    return blocked, (x0, y0)


def _astar(blocked, s, t):
    h, w = blocked.shape
    if blocked[s[1], s[0]] or blocked[t[1], t[0]]:
        return None
    dist, heap = {s: 0.0}, [(0.0, s)]
    while heap:
        _, u = heapq.heappop(heap)
        if u == t:
            return dist[u] * GRID_RES
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            v = (u[0] + di, u[1] + dj)
            if not (0 <= v[0] < w and 0 <= v[1] < h) or blocked[v[1], v[0]]:
                continue
            if di and dj and (blocked[u[1], v[0]] or blocked[v[1], u[0]]):
                continue
            nd = dist[u] + (1.4142 if di and dj else 1.0)
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(heap, (nd + math.hypot(t[0] - v[0], t[1] - v[1]), v))
    return None


def reference_path_length(spec):
    """Shortest collision-free length dock -> checkpoints in order -> dock, or None if some leg has no path."""
    blocked, (x0, y0) = _grid(spec)
    cell = lambda p: (int((p[0] - x0) / GRID_RES), int((p[1] - y0) / GRID_RES))     # noqa: E731
    stops = [spec["dock"]["position"]] + [c["position"] for c in spec["checkpoints"]] + [spec["dock"]["position"]]
    total = 0.0
    for a, b in zip(stops, stops[1:]):
        d = _astar(blocked, cell(a), cell(b))
        if d is None:
            return None
        total += d
    return total


def path_ratio(path_length, spec):
    ref = reference_path_length(spec)
    return None if not ref or path_length is None else path_length / ref
