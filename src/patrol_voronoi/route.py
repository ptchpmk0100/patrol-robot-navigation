"""Routes along the Voronoi graph: connect a point to the skeleton, search with a clearance-aware cost, return a path the controller can follow."""
import heapq
import math

import networkx as nx
import numpy as np

from .graph import SQ2, VoronoiGraph

CLEARANCE_REF_M = 1.5       # no extra cost for cells with at least this clearance
CLEARANCE_COST = 2.0        # cost multiplier grows by this per metre below the reference
PATH_STEP_M = 0.05          # distance between the poses of a leg's path
SMOOTH_M = 0.8              # length of the moving average that removes the skeleton's pixel staircase


def _cell_cost(g, rc):
    c = float(g.clearance[rc])
    return 1.0 + CLEARANCE_COST * max(0.0, CLEARANCE_REF_M - c)


def _connector(g, rc):
    """Shortest 8-connected path through the usable region from cell rc to the nearest skeleton pixel (a multi-step BFS); returns the path."""
    if not (0 <= rc[0] < g.shape[0] and 0 <= rc[1] < g.shape[1]):
        return None
    if rc in g.pixels:
        return [rc]
    if not g.region[rc]:
        rc = _nearest_region_cell(g, rc)
        if rc is None:
            return None
    prev, frontier, seen = {rc: None}, [rc], {rc}
    while frontier:
        nxt = []
        for cur in frontier:
            if cur in g.pixels:
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                return path[::-1]
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    q = (cur[0] + dr, cur[1] + dc)
                    if (dr or dc) and q not in seen and 0 <= q[0] < g.shape[0] and 0 <= q[1] < g.shape[1] and g.region[q]:
                        seen.add(q)
                        prev[q] = cur
                        nxt.append(q)
        frontier = nxt
    return None


def _nearest_region_cell(g, rc, max_cells=40):
    r0, c0 = rc
    best, arg = None, None
    for r in range(max(0, r0 - max_cells), min(g.shape[0], r0 + max_cells + 1)):
        for c in range(max(0, c0 - max_cells), min(g.shape[1], c0 + max_cells + 1)):
            if g.region[r, c]:
                d = (r - r0) ** 2 + (c - c0) ** 2
                if best is None or d < best:
                    best, arg = d, (r, c)
    return arg


def route_between(g: VoronoiGraph, start_xy, goal_xy):
    """Route from start to goal: connector to the skeleton, cheapest skeleton path, connector to the goal. Returns {"points": [[x, y]..], "length_m",
    "clearance_min"} or None when the two are not connected through the usable region."""
    a, b = _connector(g, g.to_cell(*start_xy)), _connector(g, g.to_cell(*goal_xy))
    if a is None or b is None:
        return None
    sa, sb = a[-1], b[-1]
    if sa == sb:
        skel = [sa]
    else:
        try:
            skel = nx.shortest_path(g.pixels, sa, sb, weight=lambda u, v, d: d["weight"] * 0.5 * (_cell_cost(g, u) + _cell_cost(g, v)))
        except nx.NetworkXNoPath:
            return None
    cells = a[:-1] + skel + b[::-1][1:]
    pts = [list(g.to_world(c)) for c in cells]
    length = sum(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(pts, pts[1:]))
    return {"cells": cells, "points": pts, "length_m": length, "clearance_min": float(min(g.clearance[c] for c in cells))}


def dense_path(points, step_m=PATH_STEP_M, smooth_m=SMOOTH_M):
    """Resample a polyline every step_m and smooth it with a moving average over smooth_m; the window shrinks towards the ends, so both ends stay put."""
    pts = np.asarray(points, dtype=float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    if s[-1] == 0.0:
        return [[round(float(v), 3) for v in pts[-1]]]
    at = np.linspace(0.0, s[-1], int(math.ceil(s[-1] / step_m)) + 1)
    even = np.stack([np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])], axis=1)
    half = int(round(0.5 * smooth_m / step_m))
    out = []
    for i in range(len(even)):
        k = min(half, i, len(even) - 1 - i)
        out.append([round(float(v), 3) for v in even[i - k:i + k + 1].mean(axis=0)])
    return out


def plan_legs(g: VoronoiGraph, start_xy, stops):
    """Legs of a patrol: start -> stop 1 -> ... -> last stop. Each leg {"to": id, "path": [[x, y]..], "length_m", "clearance_min"} or
    {"to": id, "unreachable": True}. The path runs from the leg's start to the stop itself; clearance_min is that of the route's cells."""
    legs, cur = [], start_xy
    for sid, xy in stops:
        r = route_between(g, cur, xy)
        if r is None:
            legs.append({"to": sid, "unreachable": True})
            continue
        legs.append({"to": sid, "path": dense_path([list(cur), *r["points"], list(xy)]), "length_m": round(r["length_m"], 3),
                     "clearance_min": round(r["clearance_min"], 3)})
        cur = xy
    return legs
