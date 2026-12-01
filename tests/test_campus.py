"""Public seam for the hand-built campus: layout in, deterministic SDF and metadata out."""
import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

from patrol_worlds import campus

ROOT = Path(__file__).resolve().parents[1]
CHECK_SPEC = importlib.util.spec_from_file_location("check_campus", ROOT / "tools/check_campus.py")
check_campus = importlib.util.module_from_spec(CHECK_SPEC)
CHECK_SPEC.loader.exec_module(check_campus)


def _point_in_polygon(point, polygon):
    x, y = point
    inside = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if min(a[1], b[1]) <= y <= max(a[1], b[1]) and a[1] != b[1]:
            at_x = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if at_x >= x:
                inside = not inside
        if min(a[0], b[0]) <= x <= max(a[0], b[0]) and min(a[1], b[1]) <= y <= max(a[1], b[1]):
            cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
            if abs(cross) < 1e-9:
                return True
    return inside


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(a, b, c, d):
    return (_orient(a, b, c) * _orient(a, b, d) < 0 and
            _orient(c, d, a) * _orient(c, d, b) < 0)


def _polygons_overlap(a, b):
    if any(_point_in_polygon(p, b) for p in a) or any(_point_in_polygon(p, a) for p in b):
        return True
    return any(_segments_cross(a0, a1, b0, b1)
               for a0, a1 in zip(a, a[1:] + a[:1])
               for b0, b1 in zip(b, b[1:] + b[:1]))


def _point_segment_distance(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx == dy == 0:
        return math.dist(point, a)
    u = max(0.0, min(1.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.dist(point, (a[0] + u * dx, a[1] + u * dy))


def _point_polygon_distance(point, polygon):
    if _point_in_polygon(point, polygon):
        return 0.0
    return min(_point_segment_distance(point, a, b) for a, b in zip(polygon, polygon[1:] + polygon[:1]))


def _polygon_distance(a, b):
    if _polygons_overlap(a, b):
        return 0.0
    return min([_point_polygon_distance(p, b) for p in a] + [_point_polygon_distance(p, a) for p in b])


def _polyline_samples(points, spacing=0.05):
    out = []
    for a, b in zip(points, points[1:]):
        count = max(1, math.ceil(math.dist(a, b) / spacing))
        out.extend([[a[0] + (b[0] - a[0]) * i / count, a[1] + (b[1] - a[1]) * i / count]
                    for i in range(count)])
    return out + [points[-1]]


def _model_box_polygon(sdf, name):
    block = re.search(rf'<model name="{name}">(.*?)</model>', sdf, re.S).group(1)
    pose = [float(v) for v in re.search(r'<pose>(.*?)</pose>', block).group(1).split()]
    size = [float(v) for v in re.search(r'<box><size>(.*?)</size>', block).group(1).split()]
    assert pose[3:] == [0.0, 0.0, 0.0]
    return [[pose[0] - size[0] / 2, pose[1] - size[1] / 2],
            [pose[0] + size[0] / 2, pose[1] - size[1] / 2],
            [pose[0] + size[0] / 2, pose[1] + size[1] / 2],
            [pose[0] - size[0] / 2, pose[1] + size[1] / 2]]


def _ramp_box(sdf, name):
    block = re.search(rf'<model name="{name}">(.*?)</model>', sdf, re.S).group(1)
    pose = [float(v) for v in re.search(r'<pose>(.*?)</pose>', block).group(1).split()]
    size = [float(v) for v in re.search(r'<box><size>(.*?)</size>', block).group(1).split()]
    return pose, size


def test_generation_is_byte_deterministic():
    a = campus.build_world(campus.load_layout())
    b = campus.build_world(campus.load_layout())
    assert a.sdf == b.sdf
    assert a.metadata == b.metadata


def test_campus_robot_moves_the_chassis_inertia_forward_without_changing_the_shared_model():
    campus_sdf = campus.build_world().sdf
    shared_sdf = campus.ROBOT_MODEL_FILE.read_text()
    inertial_pose = "<inertial><pose>0.10 0 0 0 0 0</pose>"
    assert inertial_pose in campus_sdf
    assert inertial_pose not in shared_sdf


def test_world_fits_inside_declared_80_by_60_m_bounds():
    built = campus.build_world()
    bounds = built.metadata["bounds"]
    assert bounds[2] - bounds[0] <= 80.0
    assert bounds[3] - bounds[1] <= 60.0
    for item in built.metadata["footprints"]:
        assert all(bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]
                   for x, y in item["polygon"]), item["name"]


def test_ramp_geometry_itself_has_one_in_twelve_slope_and_half_metre_rise():
    sdf = campus.build_world().sdf
    up_pose, up_size = _ramp_box(sdf, "campus_ramp_up")
    down_pose, down_size = _ramp_box(sdf, "campus_ramp_down")
    up_rise = abs(up_size[0] * math.sin(up_pose[4]))
    up_run = up_size[0] * math.cos(up_pose[4])
    down_rise = abs(down_size[0] * math.sin(down_pose[4]))
    down_run = down_size[0] * math.cos(down_pose[4])
    assert up_rise == pytest.approx(0.5, abs=1e-5)
    assert down_rise == pytest.approx(0.5, abs=1e-5)
    assert up_rise / up_run == pytest.approx(1 / 12, abs=1e-6)
    assert down_rise / down_run == pytest.approx(1 / 12, abs=1e-6)
    assert min(up_size[1], down_size[1]) >= 2.0


def test_every_named_entrance_is_paved_and_outside_every_building():
    md = campus.build_world().metadata
    paved = [p["polygon"] for p in md["paved_areas"]]
    buildings = [b["polygon"] for b in md["buildings"]]
    assert md["entrances"]
    for entrance in md["entrances"]:
        assert any(_point_in_polygon(entrance["position"], p) for p in paved), entrance["name"]
        assert not any(_point_in_polygon(entrance["position"], b) for b in buildings), entrance["name"]


def test_paved_area_graph_connects_all_entrances():
    md = campus.build_world().metadata
    areas = md["paved_areas"]
    graph = {i: set() for i in range(len(areas))}
    for i, a in enumerate(areas):
        for j, b in enumerate(areas[i + 1:], i + 1):
            if _polygons_overlap(a["polygon"], b["polygon"]):
                graph[i].add(j)
                graph[j].add(i)
    start = next(i for i, p in enumerate(areas) if _point_in_polygon(md["entrances"][0]["position"], p["polygon"]))
    reached, todo = {start}, [start]
    while todo:
        here = todo.pop()
        for nxt in graph[here] - reached:
            reached.add(nxt)
            todo.append(nxt)
    for entrance in md["entrances"]:
        assert any(i in reached and _point_in_polygon(entrance["position"], p["polygon"])
                   for i, p in enumerate(areas)), entrance["name"]
    assert len(md["planned_routes"]) == 4


def test_lawns_and_pond_do_not_overlap_paved_areas():
    md = campus.build_world().metadata
    for keepout in md["keepouts"]:
        for paved in md["paved_areas"]:
            assert not _polygons_overlap(keepout["polygon"], paved["polygon"]), (keepout["name"], paved["name"])


def test_every_paved_path_is_at_least_two_and_a_half_metres_wide():
    layout = campus.load_layout()
    for path in layout["paved_paths"]:
        assert min(path["rect"][2:]) >= 2.5, path["name"]


def test_no_paved_area_overlaps_a_building():
    md = campus.build_world().metadata
    for paved in md["paved_areas"]:
        for building in md["buildings"]:
            assert not _polygons_overlap(paved["polygon"], building["polygon"]), (paved["name"], building["name"])


def test_entrances_have_robot_clearance_and_stay_next_to_their_buildings():
    md = campus.build_world().metadata
    restricted = md["buildings"] + md["keepouts"]
    own = {building["name"]: building["polygon"] for building in md["buildings"]}
    for entrance in md["entrances"]:
        assert min(_point_polygon_distance(entrance["position"], item["polygon"]) for item in restricted) >= 1.0, entrance["name"]
        assert _point_polygon_distance(entrance["position"], own[entrance["building"]]) <= 2.0, entrance["name"]


def test_every_planned_route_is_continuously_paved_and_has_robot_clearance():
    md = campus.build_world().metadata
    restricted = md["buildings"] + md["keepouts"]
    for route in md["planned_routes"]:
        for point in _polyline_samples(route["waypoints"]):
            assert any(_point_in_polygon(point, paved["polygon"]) for paved in md["paved_areas"]), (route["name"], point, "not paved")
            assert min(_point_polygon_distance(point, item["polygon"]) for item in restricted) >= 1.0, (route["name"], point, "clearance")


def test_each_dropout_zone_is_reachable_beside_a_building_and_crossed_by_a_route():
    md = campus.build_world().metadata
    buildings = [building["polygon"] for building in md["buildings"]]
    zones = md["gnss_dropout_zones"]
    for zone in zones:
        assert not any(_polygons_overlap(zone["polygon"], building) for building in buildings), zone["name"]
        assert min(_polygon_distance(zone["polygon"], building) for building in buildings) <= 2.0, zone["name"]
        crossed = False
        for route in md["planned_routes"]:
            samples = _polyline_samples(route["waypoints"])
            inside = [i for i, point in enumerate(samples) if _point_in_polygon(point, zone["polygon"])]
            outside_all = [not any(_point_in_polygon(point, other["polygon"]) for other in zones) for point in samples]
            if inside and any(outside_all[:inside[0]]) and any(outside_all[inside[-1] + 1:]):
                crossed = True
                break
        assert crossed, zone["name"]


def test_each_dropout_zone_contains_at_least_eight_metres_of_a_planned_route():
    md = campus.build_world().metadata
    for zone in md["gnss_dropout_zones"]:
        longest = 0.0
        for route in md["planned_routes"]:
            samples = _polyline_samples(route["waypoints"])
            inside_m = sum(
                math.dist(a, b)
                for a, b in zip(samples, samples[1:])
                if _point_in_polygon([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], zone["polygon"])
            )
            longest = max(longest, inside_m)
        assert longest >= 8.0, (zone["name"], longest)


def test_keepout_world_geometry_equals_the_recorded_rectangles():
    built = campus.build_world()
    for keepout in built.metadata["keepouts"]:
        assert _model_box_polygon(built.sdf, keepout["name"]) == keepout["polygon"], keepout["name"]


def test_loader_rejects_non_rectangular_keepouts(tmp_path):
    layout = campus.load_layout()
    layout["lawns"][0]["polygon"] = [[0, 0], [1, 0], [0, 1]]
    path = tmp_path / "layout.json"
    path.write_text(json.dumps(layout))
    with pytest.raises(ValueError, match="rectangle"):
        campus.load_layout(path)


def test_negative_control_requires_the_mutant_wall_partner():
    missing_wall = {"pass": False, "collisions": 1, "collided_with": ["campus_ramp_up"]}
    wall_hit = {"pass": False, "collisions": 1, "collided_with": ["campus_mutant_wall"]}
    assert check_campus.negative_control_problems(missing_wall) == ["negative-control wall was not counted as a collision"]
    assert check_campus.negative_control_problems(wall_hit) == []


def test_every_parking_bay_is_two_and_a_half_metres_wide():
    bays = campus.build_world().metadata["parking"]["bays"]
    assert len(bays) >= 2
    assert all(bay["width"] == pytest.approx(2.5) for bay in bays)


def test_sdf_records_enu_spherical_coordinates_and_all_dropout_polygons():
    built = campus.build_world()
    assert "<spherical_coordinates>" in built.sdf
    assert "<heading_deg>0.0</heading_deg>" in built.sdf
    assert built.metadata["gnss_dropout_zones"]

