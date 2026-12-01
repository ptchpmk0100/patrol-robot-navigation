"""Public seams of the campus GPS-route check: maps, waypoints and the pass rules."""
import math
from pathlib import Path

import pytest
import yaml

from patrol_gnss.core import dropout_zone_at
from patrol_worlds import campus, campus_nav

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def layout():
    return campus.load_layout()


def test_static_map_marks_buildings_and_the_ramp_but_not_paths(layout):
    static = campus_nav.static_grid(layout)
    assert static.value_at(-22.0, 14.0) == campus_nav.LETHAL      # science hall
    assert static.value_at(1.0, 0.0) == campus_nav.LETHAL         # ramp: left to ticket 44
    assert static.value_at(-22.0, 7.75) == campus_nav.FREE        # entrance
    assert static.value_at(0.0, 15.0) == campus_nav.FREE          # the pond is the mask's job


def test_global_costmap_marks_and_clears_scan_obstacles_before_inflation():
    config = yaml.safe_load((ROOT / "ros2_ws/src/patrol_sim/config/campus_nav2.yaml").read_text())
    local = config["local_costmap"]["local_costmap"]["ros__parameters"]
    global_ = config["global_costmap"]["global_costmap"]["ros__parameters"]
    assert global_["plugins"].index("obstacle_layer") < global_["plugins"].index("inflation_layer")
    assert global_["obstacle_layer"] == local["obstacle_layer"]


def test_keepout_mask_forbids_lawns_and_pond_and_discourages_bare_ground(layout):
    mask = campus_nav.keepout_grid(layout)
    assert mask.value_at(0.0, 15.0) == campus_nav.LETHAL          # pond
    assert mask.value_at(0.0, -15.0) == campus_nav.LETHAL         # south lawn
    assert mask.value_at(0.0, 7.75) == campus_nav.FREE            # north cross path
    assert mask.value_at(0.0, -5.0) == campus_nav.FREE            # parking
    assert campus_nav.FREE < mask.value_at(0.0, 4.5) < campus_nav.LETHAL


def test_three_routes_run_between_entrances_on_paving_and_clear_of_the_ramp(layout):
    entrances = {e["name"]: e["position"] for e in layout["entrances"]}
    static, mask = campus_nav.static_grid(layout), campus_nav.keepout_grid(layout)
    assert len(campus_nav.ROUTES) == 3
    for name, (start, goal, _via) in campus_nav.ROUTES.items():
        points = campus_nav.route_points(layout, name)
        assert points[0] == entrances[start] and points[-1] == entrances[goal]
        assert len(points) >= 3, "a route must be given as waypoints, not only its destination"
        for a, b in zip(points, points[1:]):
            for i in range(101):
                x, y = (a[k] + (b[k] - a[k]) * i / 100 for k in (0, 1))
                assert mask.value_at(x, y) == campus_nav.FREE, (name, x, y)
                assert static.value_at(x, y) == campus_nav.FREE, (name, x, y)


def test_gps_waypoints_are_offsets_from_the_world_origin():
    coordinates = {"latitude_deg": 60.0, "longitude_deg": 10.0, "heading_deg": 0.0}
    degree = campus_nav.METRES_PER_DEGREE
    assert campus_nav.world_to_geodetic(0.0, degree, coordinates) == pytest.approx((61.0, 10.0))
    assert campus_nav.world_to_geodetic(degree, 0.0, coordinates) == pytest.approx((60.0, 12.0))   # cos 60 = 0.5
    turned = {**coordinates, "latitude_deg": 0.0, "heading_deg": 90.0}
    assert campus_nav.world_to_geodetic(degree, 0.0, turned) == pytest.approx((1.0, 10.0))


def test_footprint_touching_a_keepout_counts_even_when_the_centre_is_outside(layout):
    pond = campus_nav.keepouts(layout)["campus_pond"]
    assert campus_nav.footprint_in((0.0, 10.55, math.pi / 2), pond)     # nose 0.05 m inside
    assert not campus_nav.footprint_in((0.0, 10.55, 0.0), pond)         # side on, 0.06 m short
    assert campus_nav.footprint_in((0.0, 15.0, 0.0), pond)


def _drive(*points):
    return [{"t": float(i), "x": x, "y": y, "yaw": 0.0} for i, (x, y) in enumerate(points)]


def test_a_clean_drive_to_the_entrance_passes(layout):
    verdict = campus_nav.judge_route(layout, "north", _drive((-22, 7.75), (0, 7.75), (19.0, 7.75)), 0, [])
    assert verdict == {"pass": True, "failures": []}


@pytest.mark.parametrize("samples, collisions, partners, word", [
    (_drive((-22, 7.75), (0, 11.5), (20, 7.75)), 0, [], "keep-out"),
    (_drive((-22, 7.75), (20, 7.75)), 1, ["library"], "collision"),
    (_drive((-22, 7.75), (0, 7.75), (17.0, 7.75)), 0, [], "missed"),
    ([], 0, [], "no poses"),
])
def test_each_broken_rule_fails_the_route(layout, samples, collisions, partners, word):
    verdict = campus_nav.judge_route(layout, "north", samples, collisions, partners)
    assert verdict["pass"] is False
    assert any(word in failure for failure in verdict["failures"])


def test_a_planned_path_through_the_pond_fails_the_probe_and_a_detour_passes(layout):
    start, goal = campus_nav.PROBE_ENDS
    assert campus_nav.probe_path_problems(layout, [start, goal])
    detour = [start, (start[0], 9.5), (goal[0], 9.5), goal]
    assert campus_nav.probe_path_problems(layout, detour) == []
    assert campus_nav.probe_path_problems(layout, [])
    assert campus_nav.probe_path_problems(layout, detour[:2])           # stops short of the goal


def test_the_mask_keeps_a_margin_around_lawns_and_pond(layout):
    mask = campus_nav.keepout_grid(layout)
    assert mask.value_at(0.0, 10.65) == campus_nav.LETHAL       # 0.35 m short of the pond
    assert mask.value_at(0.0, 10.2) < campus_nav.LETHAL


def test_a_path_that_only_grazes_the_pond_fails_the_probe(layout):
    start, goal = campus_nav.PROBE_ENDS
    grazing = [start, (start[0], 10.99), (goal[0], 10.99), goal]
    assert campus_nav.probe_path_problems(layout, grazing)


def test_ramp_contact_counts_as_a_collision_on_these_routes_and_ground_does_not():
    ground = [{"t": 0.1 * i, "entities": ["patrol_bot", "ground"]} for i in range(5)]
    assert campus_nav.count_collisions(ground) == (0, [])
    touched = ground + [{"t": 0.2, "entities": ["campus_ramp_up", "patrol_bot"]},
                        {"t": 0.25, "entities": ["campus_ramp_up", "patrol_bot"]},
                        {"t": 2.0, "entities": ["patrol_bot", "library"]}]
    assert campus_nav.count_collisions(touched) == (2, ["campus_ramp_up", "library"])


def _record():
    poses = [{"t": i * 0.1, "x": -22.0 + i * 0.1, "y": 7.75, "yaw": 0.0} for i in range(50)]
    contacts = [{"t": p["t"], "entities": ["patrol_bot", "ground"]} for p in poses]
    return {"complete": True, "poses": poses, "contacts": contacts}


@pytest.mark.parametrize("damage, word", [
    (lambda r: r.update(complete=False), "did not finish"),
    (lambda r: r.update(contacts=[]), "contact"),
    (lambda r: r.update(contacts=r["contacts"][:5]), "contact"),
    (lambda r: r.update(poses=r["poses"][20:]), "start"),
    (lambda r: r.update(poses=r["poses"][:10] + r["poses"][30:]), "gap"),
    (lambda r: r.update(poses=[]), "no poses"),
])
def test_an_incomplete_record_cannot_pass(layout, damage, word):
    assert campus_nav.record_problems(campus_nav.route_points(layout, "north")[0], _record()) == []
    record = _record()
    damage(record)
    assert any(word in problem for problem in campus_nav.record_problems(campus_nav.route_points(layout, "north")[0], record))


def test_off_paving_share_counts_any_part_of_the_footprint(layout):
    # centred on the widened north path: on paving; centre y = 8.8: one side hangs over the y = 8.95 edge
    assert campus_nav.off_paving_fraction(layout, _drive((0, 7.75), (0, 8.8))) == 0.5


def test_a_drivable_ramp_keeps_only_its_side_edges_in_the_map(layout):
    static = campus_nav.static_grid(layout, ramp_drivable=True)
    x, y, length, width = campus_nav.ramp_rect(layout)
    assert static.value_at(x + length / 2, y + width / 2) == campus_nav.FREE
    assert static.value_at(x + length / 2, y - 0.05) == campus_nav.LETHAL
    assert static.value_at(x + length / 2, y + width + 0.05) == campus_nav.LETHAL


def test_only_wheels_and_caster_may_touch_a_ramp_that_is_being_crossed():
    def contact(t, collision):
        return {"t": t, "entities": ["patrol_bot", "campus_ramp_up"],
                "collisions": [f"patrol_bot::{collision}", "campus_ramp_up::link::surface"]}
    wheels = [contact(0.1, "left_wheel::left_wheel_collision"), contact(0.2, "caster::caster_collision")]
    assert campus_nav.count_collisions(wheels, ramp_drivable=True) == (0, [])
    assert campus_nav.count_collisions(wheels)[0] == 1
    chassis = [contact(0.3, "chassis::chassis_collision")]
    assert campus_nav.count_collisions(chassis, ramp_drivable=True) == (1, ["campus_ramp_up"])


def test_lethal_cells_are_counted_only_inside_the_given_rectangle():
    costmap = {"origin": (0.0, 0.0), "resolution": 1.0, "width": 4, "height": 2,
               "data": [100, 0, 100, 99,
                        0, 100, 0, 0]}
    assert campus_nav.lethal_cells(costmap, [1.0, 0.0, 3.0, 1.0]) == (3, 1)     # (cells covered, lethal)
    assert campus_nav.lethal_cells(costmap, [10.0, 10.0, 1.0, 1.0]) == (0, 0)
