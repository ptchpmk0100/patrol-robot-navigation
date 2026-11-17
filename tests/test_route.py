"""Mapping stops (ticket 19): one free point in every room, then the dock."""
import math

import pytest

from patrol_worlds import generated as g
from patrol_worlds.route import GRID_RES, room_stops


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_one_stop_per_room_then_the_dock_all_in_free_space(seed):
    w = g.generate(seed)
    stops = room_stops(w)
    assert len(stops) == len(w["rooms"]) + 1 and math.dist(stops[-1], w["dock"]) < 0.01
    for room in w["rooms"]:
        assert sum(room["x"][0] < x < room["x"][1] and room["y"][0] < y < room["y"][1] for x, y in stops[:-1]) == 1, room["id"]
    origin, size = g.map_geometry(w)
    blocked = g.inflate(g._grid(w["obstacles"], origin, size, GRID_RES), GRID_RES, 0.45)
    h = blocked.shape[0]
    for x, y in stops:
        assert not blocked[h - 1 - int((y - origin[1]) / GRID_RES), int((x - origin[0]) / GRID_RES)], (seed, x, y)


def test_stops_follow_a_sweep_top_row_west_to_east_then_bottom_row_east_to_west():
    w = g.generate(0)
    stops = room_stops(w)[:-1]
    n = len(stops) // 2
    assert all(y > 0 for _, y in stops[:n]) and all(y < 0 for _, y in stops[n:])
    assert [x for x, _ in stops[:n]] == sorted(x for x, _ in stops[:n])
    assert [x for x, _ in stops[n:]] == sorted((x for x, _ in stops[n:]), reverse=True)
