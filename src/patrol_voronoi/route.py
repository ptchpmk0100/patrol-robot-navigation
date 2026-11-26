"""Routes along the Voronoi graph: connect a point to the skeleton, search with a clearance-aware cost, return via points."""
import heapq
import math

import networkx as nx
import numpy as np

from .graph import SQ2, VoronoiGraph

CLEARANCE_REF_M = 1.5       # no extra cost for cells with at least this clearance
CLEARANCE_COST = 2.0        # cost multiplier grows by this per metre below the reference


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


def via_points(points, spacing_m):
    """Thin a dense path to one point about every spacing_m (the last point is kept by the caller as the goal)."""
    out, acc = [], 0.0
    for p, q in zip(points, points[1:]):
        acc += math.hypot(q[0] - p[0], q[1] - p[1])
        if acc >= spacing_m:
            out.append([round(q[0], 3), round(q[1], 3)])
            acc = 0.0
    return out


def plan_legs(g: VoronoiGraph, start_xy, stops, via_spacing_m=1.5):
    """Legs of a patrol: start -> stop 1 -> ... -> last stop. Each leg {"to": id, "via": [[x, y]..], "length_m", "clearance_min"} or {"to": id, "unreachable": True}."""
    legs, cur = [], start_xy
    for sid, xy in stops:
        r = route_between(g, cur, xy)
        if r is None:
            legs.append({"to": sid, "unreachable": True})
            continue
        via = via_points(r["points"], via_spacing_m)
        if via and math.hypot(via[-1][0] - xy[0], via[-1][1] - xy[1]) < 0.5 * via_spacing_m:
            via = via[:-1]
        legs.append({"to": sid, "via": via, "length_m": round(r["length_m"], 3), "clearance_min": round(r["clearance_min"], 3)})
        cur = xy
    return legs
