"""Showcase floor (ticket 25), seam S10: the floor plan image is the source of the walls; dock and checkpoints are reachable."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from patrol_worlds import generated as g
from patrol_worlds import showcase as sc


def read_pgm(path):
    parts = Path(path).read_bytes().split(b"\n", 3)
    w, h = map(int, parts[1].split())
    return np.frombuffer(parts[3], dtype=np.uint8).reshape(h, w)


def test_the_floor_plan_gives_walls_cabinets_and_stairs():
    obs = sc.world()["obstacles"]
    kinds = {k: sum(o["kind"] == k for o in obs) for k in ("wall", "cabinet", "stairs", "table")}
    assert kinds["cabinet"] == 4 and kinds["stairs"] == 1 and kinds["table"] == 1 and kinds["wall"] >= 8
    stairs = next(o for o in obs if o["kind"] == "stairs")
    assert stairs["size"] == pytest.approx([3.2, 4.0], abs=0.01) and stairs["pose"][0] == pytest.approx(-11 + 18.6 + 1.6, abs=0.01)


def test_plan_pixels_are_covered_exactly_by_the_boxes():
    wd = sc.world()
    a = np.asarray(wd["plan"])
    painted = ~np.all(a == (255, 255, 255), axis=2)
    h, w = painted.shape
    covered = np.zeros_like(painted)
    for o in wd["obstacles"]:
        if o["kind"] == "table":
            continue
        x0 = round((o["pose"][0] - o["size"][0] / 2 - sc.ORIGIN[0]) / sc.PX)
        x1 = round((o["pose"][0] + o["size"][0] / 2 - sc.ORIGIN[0]) / sc.PX)
        y1 = h - round((o["pose"][1] - o["size"][1] / 2 - sc.ORIGIN[1]) / sc.PX)
        y0 = h - round((o["pose"][1] + o["size"][1] / 2 - sc.ORIGIN[1]) / sc.PX)
        assert not covered[y0:y1, x0:x1].any(), o["name"]            # no overlap between boxes
        covered[y0:y1, x0:x1] = True
    assert (covered == painted).all()


def test_dock_and_checkpoints_are_connected_on_the_saved_map(tmp_path):
    d = sc.write_world(tmp_path)
    spec = json.loads((d / "mission.json").read_text())
    occ = read_pgm(d / "map.pgm") == 0
    origin = tuple(float(v) for v in next(l for l in (d / "map.yaml").read_text().splitlines() if l.startswith("origin")).split("[")[1].split("]")[0].split(",")[:2])
    pts = [spec["dock"]["position"]] + [c["position"] for c in spec["checkpoints"]]
    assert all(g.connected(occ, origin, g.MAP_RES, pts))


def test_the_map_has_the_round_table_as_a_disc_and_the_stairs_as_keep_out(tmp_path):
    d = sc.write_world(tmp_path)
    occ = read_pgm(d / "map.pgm") == 0
    origin = tuple(float(v) for v in next(l for l in (d / "map.yaml").read_text().splitlines() if l.startswith("origin")).split("[")[1].split("]")[0].split(",")[:2])
    h = occ.shape[0]
    cell = lambda x, y: (h - 1 - int((y - origin[1]) / g.MAP_RES), int((x - origin[0]) / g.MAP_RES))      # noqa: E731
    tx, ty = sc.ORIGIN[0] + 11.0, sc.ORIGIN[1] + 7.0
    assert occ[cell(tx, ty)] and occ[cell(tx + 0.8, ty)] and not occ[cell(tx + 1.0, ty)]          # radius 0.9
    assert not occ[cell(tx + 0.7, ty + 0.7)] or math.hypot(0.7, 0.7) <= 0.9 + 0.05                   # corner of the square is free
    assert occ[cell(sc.ORIGIN[0] + 20.0, sc.ORIGIN[1] + 3.0)]                                       # stairs


def test_sdf_has_a_model_per_obstacle_a_cylinder_for_the_table_and_the_robot(tmp_path):
    d = sc.write_world(tmp_path)
    sdf = (d / "world.sdf").read_text()
    wd = sc.world()
    for o in wd["obstacles"]:
        assert f'<model name="{o["name"]}">' in sdf
    assert "<cylinder><radius>0.9</radius>" in sdf and "model://patrol_bot" in sdf and '<world name="showcase">' in sdf


def test_generation_is_deterministic(tmp_path):
    a = {p.name: p.read_bytes() for p in sc.write_world(tmp_path / "a").iterdir()}
    b = {p.name: p.read_bytes() for p in sc.write_world(tmp_path / "b").iterdir()}
    assert a == b


# the demo video must show a lit scene in which something moves (ticket 25: the first recording was nearly black and the check did not notice)
def _frames(tmp_path, images):
    from PIL import Image
    paths = []
    for i, arr in enumerate(images):
        p = tmp_path / f"frame_{i:06d}.png"
        Image.fromarray(arr.astype("uint8")).save(p)
        paths.append(p)
    return paths


def _scene(brightness, robot_x=None, size=(120, 160)):
    import numpy as np
    img = np.full((*size, 3), brightness, dtype=float)
    if robot_x is not None:
        img[50:62, robot_x:robot_x + 12] = 255 - brightness          # a small robot-sized block
    return img


def test_a_lit_scene_with_a_moving_robot_passes_the_frame_check(tmp_path):
    from patrol_worlds.showcase import check_frames
    assert check_frames(_frames(tmp_path, [_scene(150, 10 + 8 * i) for i in range(12)])) == []


def test_a_nearly_black_video_is_refused(tmp_path):
    from patrol_worlds.showcase import check_frames
    problems = check_frames(_frames(tmp_path, [_scene(8, 10 + 8 * i) for i in range(12)]))
    assert any("dark" in p for p in problems)


def test_a_video_in_which_nothing_moves_is_refused(tmp_path):
    from patrol_worlds.showcase import check_frames
    problems = check_frames(_frames(tmp_path, [_scene(150, 40) for _ in range(12)]))
    assert any("nothing moves" in p for p in problems)


def test_a_video_with_too_few_frames_is_refused(tmp_path):
    from patrol_worlds.showcase import check_frames
    assert any("frames" in p for p in check_frames(_frames(tmp_path, [_scene(150, 10)] * 3)))
