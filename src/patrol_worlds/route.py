"""Stops for the mapping run of ticket 19: a free point in every room, then back to the dock.

A harness helper (the mapping run needs a robot that drives into every room), not part of the evaluator. Nav2 plans the paths
between the stops; the stops themselves are chosen on the true grid, as far from walls and furniture as the room allows.
"""
import math

import numpy as np

from . import generated as g

GRID_RES = 0.1
PLAN_RADII = (0.85, 0.7, 0.55, 0.45)      # try the widest margin first


def _free_point(world, room, blocked, origin, res):
    """The free cell of the room (clear of the inflated obstacles) closest to the room centre."""
    h = blocked.shape[0]
    cx, cy = sum(room["x"]) / 2, sum(room["y"]) / 2
    best, best_d = None, math.inf
    for j in range(h):
        y = origin[1] + (h - 1 - j + 0.5) * res
        if not room["y"][0] + 0.5 < y < room["y"][1] - 0.5:
            continue
        for i in np.nonzero(~blocked[j])[0]:
            x = origin[0] + (i + 0.5) * res
            if room["x"][0] + 0.5 < x < room["x"][1] - 0.5 and math.hypot(x - cx, y - cy) < best_d:
                best, best_d = (round(x, 3), round(y, 3)), math.hypot(x - cx, y - cy)
    return best


def room_stops(world):
    """Ordered stops for mapping: a free point in every room (top row west to east, then bottom row east to west), then the dock."""
    origin, size = g.map_geometry(world)
    occ = g._grid(world["obstacles"], origin, size, GRID_RES)
    grids = [g.inflate(occ, GRID_RES, r) for r in PLAN_RADII]
    found = {}
    for room in world["rooms"]:
        p = next((q for q in (_free_point(world, room, gr, origin, GRID_RES) for gr in grids) if q), None)
        if p is None:
            raise RuntimeError(f"no free point in room {room['id']}")
        found[room["id"]] = p
    top = sorted((p for k, p in found.items() if k.startswith("t")), key=lambda p: p[0])
    bot = sorted((p for k, p in found.items() if k.startswith("b")), key=lambda p: -p[0])
    return top + bot + [tuple(world["dock"])]
