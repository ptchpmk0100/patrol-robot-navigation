"""Seam S4 for the one hand-written world of ticket 16: the SDF, the saved map and the mission spec come from one
obstacle list, and start, checkpoints and dock are connected for a robot of the real footprint."""
import json, math
from collections import deque
from pathlib import Path

import pytest

from patrol_worlds import fixed

PKG = Path(__file__).resolve().parent.parent / "ros2_ws" / "src" / "patrol_sim"


def _read_pgm(path):
    data = Path(path).read_bytes()
    parts = data.split(b"\n", 3)
    assert parts[0] == b"P5"
    w, h = map(int, parts[1].split())
    return w, h, parts[3]


def test_generated_files_match_the_committed_ones(tmp_path):
    fixed.write_all(tmp_path)
    for rel in ("worlds/patrol_fixed.sdf", "maps/patrol_fixed.pgm", "maps/patrol_fixed.yaml", "missions/patrol_fixed.json"):
        assert (tmp_path / rel).read_bytes() == (PKG / rel).read_bytes(), rel


def test_generation_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    fixed.write_all(a); fixed.write_all(b)
    for rel in ("worlds/patrol_fixed.sdf", "maps/patrol_fixed.pgm", "missions/patrol_fixed.json"):
        assert (a / rel).read_bytes() == (b / rel).read_bytes()


def test_spec_names_three_checkpoints_in_order_and_a_dock():
    spec = json.loads((PKG / "missions" / "patrol_fixed.json").read_text())
    assert [c["id"] for c in spec["checkpoints"]] == ["cp1", "cp2", "cp3"]
    assert spec["robot"] == {"name": "patrol_bot", "half_length": 0.5, "half_width": 0.3}
    assert spec["dock"]["radius"] > 0 and spec["time_limit_s"] > 0
    assert spec["seed"] is not None and spec["world"] == "patrol_fixed"


def test_sdf_has_one_static_model_per_spec_obstacle():
    spec = json.loads((PKG / "missions" / "patrol_fixed.json").read_text())
    sdf = (PKG / "worlds" / "patrol_fixed.sdf").read_text()
    for o in spec["obstacles"]:
        assert f'<model name="{o["name"]}">' in sdf
    assert sdf.count("<static>true</static>") >= len(spec["obstacles"])


def test_map_marks_obstacles_and_leaves_checkpoints_free():
    spec = json.loads((PKG / "missions" / "patrol_fixed.json").read_text())
    w, h, px = _read_pgm(PKG / "maps" / "patrol_fixed.pgm")
    res, (ox, oy) = fixed.MAP_RES, fixed.MAP_ORIGIN

    def cell(x, y):
        return int((x - ox) / res), h - 1 - int((y - oy) / res)

    for o in spec["obstacles"]:
        cx, cy = cell(o["pose"][0], o["pose"][1])
        assert px[cy * w + cx] == 0, o["name"]
    for p in [spec["start_pose"][:2], spec["dock"]["position"]] + [c["position"] for c in spec["checkpoints"]]:
        cx, cy = cell(*p)
        assert px[cy * w + cx] == 254, p


def test_all_places_are_connected_for_the_robot_radius():
    spec = json.loads((PKG / "missions" / "patrol_fixed.json").read_text())
    w, h, px = _read_pgm(PKG / "maps" / "patrol_fixed.pgm")
    res, (ox, oy) = fixed.MAP_RES, fixed.MAP_ORIGIN
    r_cells = math.ceil(0.6 / res)          # a little over the footprint's circumscribed radius (0.58 m)
    blocked = [False] * (w * h)
    for j in range(h):
        for i in range(w):
            if px[j * w + i] != 254:
                for dj in range(-r_cells, r_cells + 1):
                    for di in range(-r_cells, r_cells + 1):
                        if di * di + dj * dj <= r_cells * r_cells and 0 <= i + di < w and 0 <= j + dj < h:
                            blocked[(j + dj) * w + i + di] = True
    def cell(p):
        return int((p[0] - ox) / res), h - 1 - int((p[1] - oy) / res)
    start = cell(spec["start_pose"][:2])
    seen, q = {start}, deque([start])
    while q:
        i, j = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (i + di, j + dj)
            if 0 <= n[0] < w and 0 <= n[1] < h and n not in seen and not blocked[n[1] * w + n[0]]:
                seen.add(n); q.append(n)
    for p in [spec["dock"]["position"]] + [c["position"] for c in spec["checkpoints"]]:
        assert cell(p) in seen, p
