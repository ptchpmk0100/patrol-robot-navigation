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


def test_the_floor_plan_gives_the_factory_zones():
    obs = sc.world()["obstacles"]
    kinds = {}
    for o in obs:
        kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
    assert kinds["rack"] == 2 and kinds["machine"] == 1 and kinds["press"] == 1 and kinds["vehicle"] == 1
    assert kinds["station"] == 2 and kinds["stack"] == 2 and kinds["bench"] == 1 and kinds["fence"] >= 4 and kinds["wall"] >= 4
    press = next(o for o in obs if o["kind"] == "press")
    assert press["size"] == pytest.approx([4.0, 2.8], abs=0.01)              # the keep-out: a heavy press, 4 x 2.8 m
    racks = [o for o in obs if o["kind"] == "rack"]
    assert all(r["size"] == pytest.approx([7.9, 1.5], abs=0.01) for r in racks)      # three 2.64 m rack bays each


def test_plan_pixels_are_covered_exactly_by_the_boxes():
    wd = sc.world()
    a = np.asarray(wd["plan"])
    painted = ~np.all(a == (255, 255, 255), axis=2)
    h, w = painted.shape
    covered = np.zeros_like(painted)
    for o in wd["obstacles"]:
        x0 = round((o["pose"][0] - o["size"][0] / 2 - sc.ORIGIN[0]) / sc.PX)
        x1 = round((o["pose"][0] + o["size"][0] / 2 - sc.ORIGIN[0]) / sc.PX)
        y1 = h - round((o["pose"][1] - o["size"][1] / 2 - sc.ORIGIN[1]) / sc.PX)
        y0 = h - round((o["pose"][1] + o["size"][1] / 2 - sc.ORIGIN[1]) / sc.PX)
        assert not covered[y0:y1, x0:x1].any(), o["name"]            # no overlap between boxes
        covered[y0:y1, x0:x1] = True
    assert (covered == painted).all()


def _map(d):
    occ = read_pgm(d / "map.pgm") == 0
    origin = tuple(float(v) for v in next(l for l in (d / "map.yaml").read_text().splitlines() if l.startswith("origin")).split("[")[1].split("]")[0].split(",")[:2])
    return occ, origin


def test_dock_and_checkpoints_are_connected_on_the_saved_map(tmp_path):
    d = sc.write_world(tmp_path)
    spec = json.loads((d / "mission.json").read_text())
    occ, origin = _map(d)
    pts = [spec["dock"]["position"]] + [c["position"] for c in spec["checkpoints"]]
    assert all(g.connected(occ, origin, g.MAP_RES, pts))


def test_the_patrol_has_wide_clearance_at_every_stop(tmp_path):
    d = sc.write_world(tmp_path)
    spec = json.loads((d / "mission.json").read_text())
    occ, origin = _map(d)
    h = occ.shape[0]
    for p in [spec["dock"]["position"]] + [c["position"] for c in spec["checkpoints"]]:
        r = round(1.0 / g.MAP_RES)                                    # nothing within 1.0 m of a stop
        ci, cj = h - 1 - int((p[1] - origin[1]) / g.MAP_RES), int((p[0] - origin[0]) / g.MAP_RES)
        assert not occ[max(ci - r, 0):ci + r + 1, max(cj - r, 0):cj + r + 1].any(), p


def test_the_machine_cell_has_a_gate_the_robot_can_pass(tmp_path):
    d = sc.write_world(tmp_path)
    occ, origin = _map(d)
    # a point inside the cell (south of the machine, inside the fence) must be reachable from the aisle outside
    inside = [sc.ORIGIN[0] + 17.5, sc.ORIGIN[1] + 8.3]
    outside = [sc.ORIGIN[0] + 17.5, sc.ORIGIN[1] + 5.0]
    assert all(g.connected(occ, origin, g.MAP_RES, [outside, inside]))


def test_sdf_has_a_collision_model_per_obstacle_and_the_robot(tmp_path):
    d = sc.write_world(tmp_path)
    sdf = (d / "world.sdf").read_text()
    wd = sc.world()
    for o in wd["obstacles"]:
        assert f'<model name="{o["name"]}">' in sdf
    assert '<world name="showcase">' in sdf and '<model name="patrol_bot">' in sdf and "model://patrol_bot" not in sdf


def test_every_visual_mesh_sits_inside_an_obstacle_footprint_so_the_scan_matches_the_map():
    """The LiDAR sees visuals, the map and the evaluator see the plan boxes: a mesh outside every box would be an obstacle the map does not have."""
    wd = sc.world()
    boxes = [(o["pose"][0], o["pose"][1], o["size"][0] / 2, o["size"][1] / 2) for o in wd["obstacles"]]
    for kind_name, (x, y, hx, hy) in sc.mesh_footprints(wd):
        assert any(abs(x - bx) + hx <= bhx + 0.12 and abs(y - by) + hy <= bhy + 0.12 for bx, by, bhx, bhy in boxes), kind_name


def test_the_showcase_robot_only_differs_from_the_benchmark_robot_in_looks_and_a_chase_camera():
    import re
    base = (Path(__file__).resolve().parents[1] / "ros2_ws/src/patrol_sim/models/patrol_bot/model.sdf").read_text()
    show = sc.showcase_robot(base, "1 2 0.16 0 0 0")
    strip = lambda t: re.sub(r"\s+", " ", re.sub(r'<visual name="[^"]*">.*?</visual>', "", t, flags=re.S))      # noqa: E731
    camera = re.search(r'<sensor name="chase_camera".*?</sensor>', show, flags=re.S).group(0)
    assert 'type="camera"' in camera and "chase/image" in camera
    same = lambda t: strip(t.replace(camera, "")).replace("<pose>1 2 0.16 0 0 0</pose>", "<pose>0 0 0.16 0 0 0</pose>")      # noqa: E731
    assert same(show) == strip(base)                       # collisions, inertia, sensors, joints, drive plugin: identical
    assert show.count("<visual") >= 12                     # and a real set of visuals instead of five plain shapes


def test_the_robot_visuals_stay_below_the_height_the_lidar_can_hit_on_the_robot():
    base = (Path(__file__).resolve().parents[1] / "ros2_ws/src/patrol_sim/models/patrol_bot/model.sdf").read_text()
    for name, top in sc.robot_visual_tops():
        assert top <= 0.19 + 1e-9 or name.startswith("lidar"), (name, top)       # lidar at +0.35, beams reach the body only above +0.19


def test_the_fuel_models_used_are_in_the_manifest_with_an_open_licence():
    man = json.loads((Path(__file__).resolve().parents[1] / "assets/showcase_assets.json").read_text())["models"]
    dirs = {m["dir"] for m in man}
    assert all(m["license"] in ("CC0-1.0", "CC-BY-4.0") for m in man)
    assert sc.fuel_dirs_used() <= dirs


def test_gazebo_accepts_the_generated_worlds(tmp_path):
    """The parser of Gazebo itself (gz sdf -k) is the judge of the SDF: a pose with three values passed every string test once."""
    import shutil, subprocess
    if shutil.which("gz") is None:
        pytest.skip("gz is not installed")
    d = sc.write_world(tmp_path)
    for name in ("world.sdf", "world_video.sdf"):
        r = subprocess.run(["gz", "sdf", "-k", str(d / name)], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and "Error" not in r.stdout + r.stderr, (name, r.stdout[-600:], r.stderr[-600:])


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
