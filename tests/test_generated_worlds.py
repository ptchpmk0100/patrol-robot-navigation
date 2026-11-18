"""Seam S5: the seeded world generator (ticket 18). A seed and the difficulty parameters in, four files out
(world.sdf, map.pgm, map.yaml, mission.json). Connectivity is judged from the written map and mission files, not from the
generator's own obstacle list."""
import json, math, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

from patrol_worlds import generated as g

SRC = str(Path(__file__).resolve().parent.parent / "src")


def files(d):
    return {p.name: p.read_bytes() for p in sorted(Path(d).iterdir())}


def read_pgm(path):
    data = Path(path).read_bytes()
    parts = data.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    return np.frombuffer(parts[3], dtype=np.uint8).reshape(h, w)


def origin_of(map_yaml):
    line = next(l for l in Path(map_yaml).read_text().splitlines() if l.startswith("origin"))
    return tuple(float(v) for v in line.split("[")[1].split("]")[0].split(",")[:2])


def points_connected(folder):
    """Start, dock and every checkpoint, read from the written files, connected for the robot radius on the saved map."""
    spec = json.loads((Path(folder) / "mission.json").read_text())
    occ = read_pgm(Path(folder) / "map.pgm") == 0
    pts = [spec["start_pose"][:2], spec["dock"]["position"]] + [c["position"] for c in spec["checkpoints"]]
    return g.connected(occ, origin_of(Path(folder) / "map.yaml"), g.MAP_RES, pts)


def test_connected_on_a_hand_made_grid():
    occ = np.zeros((20, 20), dtype=bool)
    occ[:, 10] = True                                        # a wall across the whole grid
    pts_same_side, pts_other_side = [(0.25, 0.25), (0.25, 0.75)], [(0.25, 0.25), (0.75, 0.25)]
    assert g.connected(occ, (0.0, 0.0), 0.05, pts_same_side, inflate_m=0.1) == [True, True]
    assert g.connected(occ, (0.0, 0.0), 0.05, pts_other_side, inflate_m=0.1) == [True, False]
    occ[8:12, 10] = False                                    # a 0.2 m gap: too narrow for a 0.2 m radius, open for 0.05 m
    assert g.connected(occ, (0.0, 0.0), 0.05, pts_other_side, inflate_m=0.2) == [True, False]
    assert g.connected(occ, (0.0, 0.0), 0.05, pts_other_side, inflate_m=0.05) == [True, True]


def test_same_seed_gives_byte_identical_files(tmp_path):
    a = files(g.write_world(g.generate(7), tmp_path / "a"))
    b = files(g.write_world(g.generate(7), tmp_path / "b"))
    assert a == b and set(a) == {"world.sdf", "map.pgm", "map.yaml", "mission.json"}


def test_same_seed_is_identical_across_processes(tmp_path):
    for out in ("p", "q"):
        subprocess.run([sys.executable, "-m", "patrol_worlds.generated", "--seeds", "11", "--out", str(tmp_path / out)],
                       check=True, capture_output=True, env={"PYTHONPATH": SRC, "PYTHONHASHSEED": out == "q" and "1" or "2"})
    assert files(tmp_path / "p" / "gen_s11") == files(tmp_path / "q" / "gen_s11")
    assert files(tmp_path / "p" / "gen_s11") == files(g.write_world(g.generate(11), tmp_path / "r"))


def test_different_seeds_give_different_worlds():
    assert g.generate(1)["obstacles"] != g.generate(2)["obstacles"]


@pytest.mark.parametrize("seed", range(30))
def test_start_checkpoints_and_dock_are_connected_on_the_saved_map(tmp_path, seed):
    d = g.write_world(g.generate(seed), tmp_path)
    assert all(points_connected(d)), seed


def test_the_map_marks_every_obstacle_centre_and_leaves_places_free(tmp_path):
    d = g.write_world(g.generate(5), tmp_path)
    occ = read_pgm(d / "map.pgm") == 0
    spec = json.loads((d / "mission.json").read_text())
    ox, oy = origin_of(d / "map.yaml")
    h = occ.shape[0]
    cell = lambda p: (int((p[0] - ox) / g.MAP_RES), h - 1 - int((p[1] - oy) / g.MAP_RES))     # noqa: E731
    for o in spec["obstacles"]:
        i, j = cell(o["pose"])
        assert occ[j, i], o["name"]
    for p in [spec["dock"]["position"]] + [c["position"] for c in spec["checkpoints"]]:
        i, j = cell(p)
        assert not occ[j, i], p


def test_sdf_has_one_static_model_per_obstacle_and_the_robot(tmp_path):
    w = g.generate(3)
    sdf = g.sdf(w)
    for o in w["obstacles"]:
        assert f'<model name="{o["name"]}">' in sdf
    assert sdf.count("<static>true</static>") >= len(w["obstacles"])
    assert "model://patrol_bot" in sdf and f'<world name="{w["name"]}">' in sdf
    assert len({o["name"] for o in w["obstacles"]}) == len(w["obstacles"])         # unique model names


def test_every_room_has_a_doorway_to_the_corridor():
    w = g.generate(4)
    for room in w["rooms"]:
        assert any(d["room"] == room["id"] and abs(abs(d["center"][1]) - (w["corridor_width"] / 2 + g.WALL_T / 2)) < 1e-6
                   for d in w["doors"]), room["id"]


def test_furniture_keeps_the_minimum_gap_to_each_other_and_stays_clear_of_doorways():
    for seed in range(15):
        w = g.generate(seed, clutter_density=1.0)
        furn = [o for o in w["obstacles"] if o["kind"] != "wall"]
        for i, a in enumerate(furn):
            for b in furn[i + 1:]:
                assert g._aabb_gap(g._aabb(a), g._aabb(b)) >= g.MIN_GAP - 1e-9, (seed, a["name"], b["name"])
            for d in w["doors"]:
                assert math.dist(a["pose"][:2], d["center"]) >= g.APRON, (seed, a["name"])


# --- difficulty parameters change the geometry ------------------------------------------------------------------

def corridor_wall_y(w):
    return max(o["pose"][1] for o in w["obstacles"] if o["name"].startswith("cwall_t"))


def test_corridor_width_moves_the_corridor_walls():
    narrow, wide = g.generate(9, corridor_width=1.6), g.generate(9, corridor_width=3.0)
    assert corridor_wall_y(narrow) == pytest.approx(0.9, abs=1e-3)               # 1.6 / 2 + wall thickness / 2
    assert corridor_wall_y(wide) == pytest.approx(1.6, abs=1e-3)
    assert corridor_wall_y(wide) - corridor_wall_y(narrow) == pytest.approx(0.7, abs=1e-3)


def test_clutter_density_changes_the_amount_of_furniture():
    def furniture(d):
        return sum(o["kind"] != "wall" for o in g.generate(9, clutter_density=d)["obstacles"])
    assert furniture(0.0) == 0
    assert furniture(0.5) > furniture(0.0)
    assert furniture(1.0) > furniture(0.5)


def test_moving_obstacles_are_listed_in_the_spec_with_a_route_across_the_corridor():
    assert g.generate(9)["moving_obstacles"] == []
    w = g.generate(9, moving=3)
    assert len(w["moving_obstacles"]) == 3 and g.spec(w)["difficulty"]["moving"] == 3
    half = w["corridor_width"] / 2 - 0.3            # a mover (0.5 m wide) crosses the hall from one side to the other, inside the walls
    for m in w["moving_obstacles"]:
        (x0, y0), (x1, y1) = m["route"]
        assert x0 == x1 and y0 == pytest.approx(-half) and y1 == pytest.approx(half) and m["speed"] > 0


def test_difficulty_values_outside_the_range_are_refused():
    with pytest.raises(ValueError):
        g.generate(1, corridor_width=1.0)
    with pytest.raises(ValueError):
        g.generate(1, clutter_density=1.5)
