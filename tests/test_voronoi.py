"""Ticket 33: the Voronoi graph builder. Seam: a map in, a graph out. Maps are drawn as text (row 0 = top, '#' obstacle); resolution 0.1 m."""
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from patrol_voronoi import build_graph, plan_legs
from patrol_voronoi.graph import load_map_yaml

RES = 0.1


def pic(rows):
    return np.array([[ch != "#" for ch in row] for row in rows])


def box(w, h, inner=()):
    rows = ["#" * w] + ["#" + "." * (w - 2) + "#" for _ in range(h - 2)] + ["#" * w]
    for r0, r1, c0, c1 in inner:
        for r in range(r0, r1 + 1):
            rows[r] = rows[r][:c0] + "#" * (c1 - c0 + 1) + rows[r][c1 + 1:]
    return rows


def build(rows, radius=0.3, prune=0.6):
    return build_graph(pic(rows), RES, (0.0, 0.0), radius, prune)


def brute_clearance(free, rc):
    obst = np.argwhere(~np.pad(free, 1, constant_values=False))
    p = np.array(rc) + 1
    return float(np.min(np.hypot(obst[:, 0] - p[0], obst[:, 1] - p[1])) * RES)


def test_a_straight_corridor_is_one_edge_whose_clearance_is_half_the_width():
    rows = ["#" * 60] + ["#" + "." * 58 + "#" for _ in range(11)] + ["#" * 60]            # 11 free rows = 1.1 m wide, 5.8 m long
    g = build(rows, radius=0.3)
    assert len(g.components()) == 1 and len(g.edges) == 1
    e = g.edges[0]
    assert e["clearance_mean"] == pytest.approx(0.6, abs=0.03)        # centre line of 11 cells: 6 cells to the wall = 0.6 m (cell-centre distance)
    assert e["clearance_min"] >= 0.3 - 1e-6
    assert e["length_m"] == pytest.approx(5.8 - 2 * 0.3, abs=0.35)     # the usable region stops one robot radius short of the end walls


def test_a_t_junction_has_a_degree_three_node_and_three_edges():
    rows = ["#" * 50] + ["#" + "." * 48 + "#" for _ in range(11)] + ["#" * 50]
    rows = [r for r in rows]
    stem = ["#" + "#" * 19 + "." * 11 + "#" * 18 + "#" for _ in range(25)]               # a 1.1 m wide stem going down from the middle
    rows = rows[:-1] + stem + ["#" * 50]
    g = build(rows, radius=0.3)
    assert len(g.components()) == 1
    assert sorted(n["degree"] for n in g.nodes.values()).count(3) == 1
    assert len(g.edges) == 3


def test_a_ring_corridor_keeps_its_loop():
    rows = box(60, 60, inner=[(15, 44, 15, 44)])                                      # a solid block in the middle: a ring corridor 1.4 m wide
    g = build(rows, radius=0.3)
    assert len(g.components()) == 1
    assert len(g.edges) >= 1
    import networkx as nx
    assert len(nx.cycle_basis(g.pixels)) == 1


def test_two_rooms_joined_by_a_door_are_one_component_and_a_sealed_room_is_a_second():
    rows = box(80, 40, inner=[(1, 38, 39, 40)])                                       # a full wall splits the box into two rooms
    for r in range(17, 24):
        rows[r] = rows[r][:39] + ".." + rows[r][41:]                                  # a 0.7 m door
    g = build(rows, radius=0.3)
    assert len(g.components()) == 1
    sealed = box(80, 40, inner=[(1, 38, 39, 40)])
    assert len(build(sealed, radius=0.3).components()) == 2


def test_a_door_narrower_than_the_robot_separates_the_rooms():
    rows = box(80, 40, inner=[(1, 38, 39, 40)])
    for r in range(18, 22):
        rows[r] = rows[r][:39] + ".." + rows[r][41:]                                  # 0.4 m door, robot radius 0.3 needs 0.6 m
    assert len(build(rows, radius=0.3).components()) == 2


def test_every_edge_clearance_is_the_brute_force_minimum_over_its_cells():
    rows = box(70, 50, inner=[(10, 20, 10, 25), (28, 40, 40, 60)])
    g = build(rows, radius=0.3)
    free = pic(rows)
    assert g.edges
    for e in g.edges:
        cells = [(g.shape[0] - 1 - int(round(y / RES - 0.5)), int(round(x / RES - 0.5))) for x, y in e["points"]]
        assert e["clearance_min"] == pytest.approx(min(brute_clearance(free, c) for c in cells), abs=1e-3)
        assert e["clearance_min"] >= 0.3 - 1e-6                                      # the robot fits along every edge


def test_short_spurs_are_pruned_but_a_long_dead_end_corridor_stays():
    rows = box(60, 30)
    rows[1] = rows[1][:20] + "##" + rows[1][22:]                                      # a bump in the wall makes a short skeleton spur
    short = build(rows, radius=0.3, prune=0.8)
    unpruned = build(rows, radius=0.3, prune=0.0)
    assert len(short.edges) <= len(unpruned.edges)
    dead = ["#" * 60] + ["#" + "." * 58 + "#" for _ in range(9)] + ["#" * 60]         # a dead-end corridor 5.8 m long is not a spur
    assert any(e["length_m"] > 4.0 for e in build(dead, radius=0.3).edges) or len(build(dead, radius=0.3).nodes) == 1


def test_routes_leave_the_wall_alone_and_report_unreachable_stops():
    rows = box(80, 40, inner=[(1, 38, 39, 40)])
    for r in range(17, 24):
        rows[r] = rows[r][:39] + ".." + rows[r][41:]
    g = build(rows, radius=0.3)
    legs = plan_legs(g, (1.0, 2.0), [("a", (7.0, 2.0)), ("b", (7.0, 3.0))])
    assert "unreachable" not in legs[0] and legs[0]["clearance_min"] >= 0.3 - 1e-6
    assert legs[0]["length_m"] >= math.hypot(6.0, 0.0) - 1e-6
    sealed = build(box(80, 40, inner=[(1, 38, 39, 40)]), radius=0.3)
    assert plan_legs(sealed, (1.0, 2.0), [("a", (7.0, 2.0))]) == [{"to": "a", "unreachable": True}]


def test_a_leg_carries_a_dense_smooth_path_from_the_start_to_the_stop_that_keeps_the_routes_clearance():
    rows = box(80, 60, inner=[(20, 40, 25, 55)])                                      # a block in the middle: the way round it has corners
    free = pic(rows)
    g = build(rows, radius=0.3)
    leg = plan_legs(g, (1.0, 3.0), [("a", (7.0, 3.0))])[0]
    path = leg["path"]
    assert math.dist(path[0], (1.0, 3.0)) <= 0.15 and path[-1] == [7.0, 3.0]
    assert max(math.dist(p, q) for p, q in zip(path, path[1:])) <= 0.15              # dense enough for pure pursuit to follow
    headings = [math.atan2(q[1] - p[1], q[0] - p[0]) for p, q in zip(path, path[1:]) if math.dist(p, q) > 0.02]
    turns = [abs(math.atan2(math.sin(b - a), math.cos(b - a))) for a, b in zip(headings, headings[1:])]
    assert max(turns[:-5]) < math.radians(30)                                         # no 45 or 90 degree pixel staircase (the last step onto the stop aside)
    cells = [(g.shape[0] - 1 - int(y / RES), int(x / RES)) for x, y in path]
    assert min(brute_clearance(free, c) for c in cells) >= leg["clearance_min"] - 1.5 * RES


def test_a_route_prefers_the_wider_of_two_ways():
    rows = box(80, 50, inner=[(1, 48, 39, 40)])
    for r in range(8, 13):
        rows[r] = rows[r][:39] + ".." + rows[r][41:]                                  # narrow door high up: 0.5 m clear to each side
    for r in range(27, 44):
        rows[r] = rows[r][:39] + ".." + rows[r][41:]                                  # wide door low down
    g = build(rows, radius=0.2)
    leg = plan_legs(g, (1.0, 2.5), [("a", (7.0, 2.5))])[0]
    assert leg["clearance_min"] > 0.45, leg                                           # the narrow door would give at most 0.25 m


def test_load_map_yaml_reads_a_nav2_map(tmp_path):
    (tmp_path / "m.pgm").write_bytes(b"P5\n4 2\n255\n" + bytes([254, 0, 254, 205, 254, 254, 0, 254]))
    (tmp_path / "m.yaml").write_text("image: m.pgm\nresolution: 0.05\norigin: [-1.0, 2.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    free, res, ox, oy = load_map_yaml(tmp_path / "m.yaml")
    assert free.tolist() == [[True, False, True, False], [True, True, False, True]]      # 205 (unknown) is not free
    assert (res, ox, oy) == (0.05, -1.0, 2.0)
