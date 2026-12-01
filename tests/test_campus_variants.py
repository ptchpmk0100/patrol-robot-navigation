"""Campus variants for the benchmark, and how one run is classified."""
import json
import math

import pytest

from patrol_eval.core import evaluate
from patrol_worlds import campus, campus_nav, campus_variants as cv


@pytest.fixture(scope="module")
def layout():
    return campus.load_layout()


def test_there_is_a_plain_variant_and_one_for_each_of_the_three_disturbances(layout):
    assert set(cv.VARIANTS) == {"base", "parked_cars", "pedestrians", "gnss_dropout"}
    assert cv.build(layout, "base") == (layout, "", [])


def test_parked_cars_stand_in_parking_bays(layout):
    _layout, models, movers = cv.build(layout, "parked_cars")
    assert models.count("<model name=\"parked_car_") >= 4 and movers == []


def test_every_route_is_crossed_by_a_pedestrian(layout):
    _layout, models, movers = cv.build(layout, "pedestrians")
    for name in campus_nav.ROUTES:
        points = campus_nav.route_points(layout, name)
        assert any(cv.crosses(points, mover["route"]) for mover in movers), name
    assert all(f'<model name="{m["name"]}">' in models for m in movers)


def test_a_pedestrian_step_overlapping_the_grown_robot_footprint_is_held():
    assert cv.mover_step_overlaps_robot((0.84, 0.0), cv.PEDESTRIAN_SIZE, (0.0, 0.0, 0.0))
    assert not cv.mover_step_overlaps_robot((0.86, 0.0), cv.PEDESTRIAN_SIZE, (0.0, 0.0, 0.0))


def test_pedestrian_overlap_uses_the_robot_yaw():
    robot = (2.0, 3.0, math.pi / 2)
    assert cv.mover_step_overlaps_robot((2.0, 3.84), cv.PEDESTRIAN_SIZE, robot)
    assert not cv.mover_step_overlaps_robot((2.86, 3.0), cv.PEDESTRIAN_SIZE, robot)


def test_dropout_variant_adds_a_zone_on_every_route_without_changing_the_original(layout):
    before = json.dumps(layout)
    changed, _models, _movers = cv.build(layout, "gnss_dropout")
    assert json.dumps(layout) == before
    added = changed["gnss_dropout_zones"][len(layout["gnss_dropout_zones"]):]
    for name in campus_nav.ROUTES:
        points = campus_nav.route_points(layout, name)
        assert any(cv.crosses(points, [*zone["polygon"], zone["polygon"][0]]) for zone in added), name


def _record(path, layout, name, poses, contacts=(), harness=True):
    rows = [{"type": "header", "schema": 1, "world": layout["name"], "seed": "1", "physics_dt": 0.004}]
    rows += [{"type": "pose", "t": i * 1.0, "wall": i * 1.0, "poses": {"patrol_bot": [x, y, 0.15, 0, 0, 0, 1]}}
             for i, (x, y) in enumerate(poses)]
    rows += list(contacts)
    if harness:
        rows.append({"type": "harness", "pose_rows": len(poses), "aborted": False, "stalls": 0, "wall_s": 1.0,
                     "contact_events": len(contacts), "commands": 0})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _straight(layout, name):
    (x0, y0), (x1, y1) = campus_nav.route_points(layout, name)[0], campus_nav.route_points(layout, name)[-1]
    return [(x0 + (x1 - x0) * i / 50, y0 + (y1 - y0) * i / 50) for i in range(51)]


def test_the_shared_evaluator_passes_a_clean_run_and_it_classifies_as_ok(layout, tmp_path):
    record = _record(tmp_path / "r.jsonl", layout, "north", _straight(layout, "north"))
    result = evaluate(cv.evaluation_spec(layout, "north"), record)
    assert result["pass"], result["reasons"]
    assert cv.classify(result, finished=True, valid=True) == "ok"


def test_runs_are_classified_as_collision_hang_or_dropped(layout, tmp_path):
    spec = cv.evaluation_spec(layout, "north")
    path = _straight(layout, "north")
    hit = [{"type": "contact", "t": 3.0, "entities": ["patrol_bot", "parked_car_1"], "collisions": ["a", "b"]}]
    collided = evaluate(spec, _record(tmp_path / "c.jsonl", layout, "north", path, hit))
    assert cv.classify(collided, finished=True, valid=True) == "collision"
    short = evaluate(spec, _record(tmp_path / "h.jsonl", layout, "north", path[:20]))
    assert cv.classify(short, finished=False, valid=True) == "hang"
    cut = evaluate(spec, _record(tmp_path / "d.jsonl", layout, "north", path, harness=False))
    assert cv.classify(cut, finished=True, valid=True) == "dropped"
    clean = evaluate(spec, _record(tmp_path / "m.jsonl", layout, "north", path))
    assert cv.classify(clean, finished=True, valid=False) == "dropped"      # the variant did not happen
    assert cv.classify(None, finished=False, valid=True) == "dropped"


def test_a_parked_car_stands_close_beside_every_route_without_blocking_it(layout):
    _layout, models, _movers = cv.build(layout, "parked_cars")
    for name in campus_nav.ROUTES:
        points = campus_nav.route_points(layout, name)
        gaps = [cv.gap_to_route(points, car) for car in cv.cars(layout)]
        assert 0.6 <= min(gaps) <= 1.0, (name, min(gaps))      # near enough to matter, wide enough to pass
    assert models.count("<model name=\"parked_car_") == len(cv.cars(layout))


def test_a_variant_that_did_not_happen_is_reported(layout):
    assert cv.variant_problem("base", "north", launch_log="", movers=None) is None
    quiet = {"moved_m": {name: 30.0 for name in cv.PEDESTRIAN_PATHS}, "failed_requests": 0, "requests": 100,
             "yielded_s": {"walker_north": 4.0}}
    assert cv.variant_problem("pedestrians", "north", launch_log="", movers=quiet) is None
    assert cv.variant_problem("pedestrians", "north", launch_log="", movers=None)
    assert cv.variant_problem("pedestrians", "north", launch_log="", movers={**quiet, "failed_requests": 90})
    assert cv.variant_problem("gnss_dropout", "north", launch_log="GNSS dropout zone: extra_north", movers=None) is None
    assert cv.variant_problem("gnss_dropout", "north", launch_log="GNSS dropout zone: library_shadow", movers=None)
    stuck = {**quiet, "moved_m": {**quiet["moved_m"], "walker_spine": 0.0}}
    assert cv.variant_problem("pedestrians", "north", launch_log="", movers=stuck)
    assert cv.met_walker("north", quiet) and not cv.met_walker("south", quiet) and not cv.met_walker("north", None)
