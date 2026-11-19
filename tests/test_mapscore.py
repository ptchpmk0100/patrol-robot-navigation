"""Map scoring (ticket 19), seam S6: a saved map (PGM + YAML) and the mission spec in, precision / recall / overlap out.
Maps are drawn by hand from the geometry of a 6 x 4 m room, so the expected values are known without running a mapper."""
import numpy as np
import pytest

from patrol_eval.mapscore import read_map, score_map

SPEC = {"start_pose": [0.0, 0.0, 0.0], "obstacles": [
    {"name": "wall_n", "pose": [0.0, 2.1, 0.0], "size": [6.4, 0.2]}, {"name": "wall_s", "pose": [0.0, -2.1, 0.0], "size": [6.4, 0.2]},
    {"name": "wall_w", "pose": [-3.1, 0.0, 0.0], "size": [0.2, 4.0]}, {"name": "wall_e", "pose": [3.1, 0.0, 0.0], "size": [0.2, 4.0]}]}
RES, ORIGIN, W, H = 0.05, (-4.0, -3.0), 160, 120


def draw(boxes, res=RES, origin=ORIGIN, size=(W, H), shift=(0.0, 0.0)):
    w, h = size
    xs = origin[0] + (np.arange(w) + 0.5) * res
    ys = origin[1] + (h - 1 - np.arange(h) + 0.5) * res
    occ = np.zeros((h, w), dtype=bool)
    for cx, cy, sx, sy in boxes:
        occ |= (np.abs(xs - cx - shift[0]) <= sx / 2)[None, :] & (np.abs(ys - cy - shift[1]) <= sy / 2)[:, None]
    return occ


def save(tmp_path, occ, res=RES, origin=ORIGIN, name="m"):
    h, w = occ.shape
    (tmp_path / f"{name}.pgm").write_bytes(f"P5\n{w} {h}\n255\n".encode() + np.where(occ, 0, 254).astype(np.uint8).tobytes())
    (tmp_path / f"{name}.yaml").write_text(f"image: {name}.pgm\nmode: trinary\nresolution: {res}\norigin: [{origin[0]}, {origin[1]}, 0.0]\n"
                                           "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    return tmp_path / f"{name}.yaml"


ROOM = [(0.0, 2.1, 6.4, 0.2), (0.0, -2.1, 6.4, 0.2), (-3.1, 0.0, 0.2, 4.0), (3.1, 0.0, 0.2, 4.0)]
# what a LiDAR sees from inside: only the inner faces, one cell thick
INNER = [(0.0, 2.0, 6.0, 0.05), (0.0, -2.0, 6.0, 0.05), (-3.0, 0.0, 0.05, 4.0), (3.0, 0.0, 0.05, 4.0)]


def test_read_map_returns_occupied_cells_origin_and_resolution(tmp_path):
    occ, origin, res = read_map(save(tmp_path, draw(ROOM)))
    assert origin == ORIGIN and res == RES and occ.shape == (H, W) and occ.sum() == draw(ROOM).sum()


def test_a_perfect_copy_scores_one(tmp_path):
    s = score_map(SPEC, save(tmp_path, draw(ROOM)))
    assert s["precision"] == pytest.approx(1.0) and s["overlap"] > 0.97


def test_inner_surface_only_still_scores_high(tmp_path):
    s = score_map(SPEC, save(tmp_path, draw(INNER)))
    assert s["precision"] > 0.97 and s["recall"] > 0.95 and s["overlap"] > 0.95


def test_an_empty_map_scores_zero(tmp_path):
    s = score_map(SPEC, save(tmp_path, draw([])))
    assert s["overlap"] == 0.0 and s["recall"] == 0.0


def test_a_map_shifted_by_a_third_of_a_metre_in_both_axes_scores_low(tmp_path):
    s = score_map(SPEC, save(tmp_path, draw(INNER, shift=(0.35, 0.35))))
    assert s["overlap"] < 0.6


def test_a_small_shift_inside_the_tolerance_is_accepted(tmp_path):
    s = score_map(SPEC, save(tmp_path, draw(INNER, shift=(0.05, 0.05))))
    assert s["overlap"] > 0.9


def test_missing_walls_cost_recall_and_spurious_blobs_cost_precision(tmp_path):
    half = score_map(SPEC, save(tmp_path, draw(INNER[:2]), name="half"))             # only north and south walls mapped
    assert half["precision"] > 0.97 and 0.4 < half["recall"] < 0.75
    blob = score_map(SPEC, save(tmp_path, draw(INNER + [(0.0, 0.0, 2.0, 2.0)]), name="blob"))     # a ghost obstacle in the middle
    assert blob["recall"] > 0.95 and blob["precision"] < 0.6


def test_map_offset_places_the_map_frame_in_the_world(tmp_path):
    # the mapper's frame starts at the robot: a map drawn around the origin, with the robot starting at (10, 5) in the world
    spec = {"start_pose": [10.0, 5.0, 0.0], "obstacles": [{**o, "pose": [o["pose"][0] + 10.0, o["pose"][1] + 5.0, 0.0]} for o in SPEC["obstacles"]]}
    path = save(tmp_path, draw(INNER))
    assert score_map(spec, path, map_offset=(10.0, 5.0))["overlap"] > 0.95
    assert score_map(spec, path)["overlap"] < 0.1                  # wrong offset: not the same place


def test_a_seed_passes_on_the_median_of_its_maps_not_on_one_map():
    from patrol_eval.mapscore import seed_verdict
    assert seed_verdict([0.887, 0.937, 0.818], 0.85) == (0.887, True)          # the seed-2 repeats of 2026-11-19: one low map does not fail it
    assert seed_verdict([0.832, 0.818, 0.937], 0.85)[1] is False               # two low maps do
    assert seed_verdict([0.85], 0.85)[1] is True and seed_verdict([0.8499], 0.85)[1] is False
    assert seed_verdict([0.9, 0.7], 0.85) == (0.8, False)                      # even count: mean of the middle two
    assert seed_verdict([], 0.85) == (0.0, False)
