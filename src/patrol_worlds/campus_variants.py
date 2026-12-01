"""Variations of the campus for the benchmark (ticket 45), and how one run is classified.

Cars and pedestrians are not in the navigation map: the stack only sees them in
its scan. ``build`` returns ``(layout, extra SDF models, moving pedestrians)``.
"""
from __future__ import annotations

import copy
import math

from patrol_worlds import campus_nav
from patrol_worlds.generated import ROBOT
from patrol_worlds.scenarios import _model

VARIANTS = ("base", "parked_cars", "pedestrians", "gnss_dropout")
CAR_SIZE, CAR_HEIGHT = (1.8, 4.2), 1.5
CAR_BAYS = ("bay_1", "bay_3", "bay_4", "bay_6", "bay_8")      # their near ends are 0.65 m off the south route
# Cars left at the kerb beside the other two routes, near side 0.75 m from the centreline: (x, y, size).
KERB_CARS = ((-9.0, 6.1, (4.2, 1.8)), (-23.65, 3.5, (1.8, 4.2)))
ROUTE_WALKER = {"north": "walker_north", "south": "walker_south", "west_spine": "walker_spine"}
ROUTE_DROPOUT = {"north": "extra_north", "south": "extra_south", "west_spine": "extra_spine"}
MAX_FAILED_REQUEST_SHARE = 0.05
PEDESTRIAN_SIZE, PEDESTRIAN_HEIGHT, PEDESTRIAN_SPEED = (0.5, 0.5), 1.7, 0.4
YIELD_IN_M, YIELD_OUT_M = 1.3, 1.6          # same as the indoor movers: a person waits when the robot is close
ROBOT_OVERLAP_MARGIN_M = 0.1
# Each walks across one route and back.
PEDESTRIAN_PATHS = {
    "walker_north": [[-6.0, 5.5], [-6.0, 9.0]],
    "walker_south": [[-14.0, -10.5], [-14.0, -6.0]],
    "walker_spine": [[-24.5, -3.0], [-19.5, -3.0]],
}
EXTRA_DROPOUT = (
    ("extra_north", [[-4.0, 7.0], [4.0, 7.0], [4.0, 8.5], [-4.0, 8.5]]),
    ("extra_south", [[-4.0, -9.0], [4.0, -9.0], [4.0, -7.5], [-4.0, -7.5]]),
    ("extra_spine", [[-23.5, -4.0], [-20.5, -4.0], [-20.5, 2.0], [-23.5, 2.0]]),
)
TIME_LIMIT_S = 240.0


def cars(layout) -> list:
    """Every parked car as ``(x, y, (size_x, size_y))``."""
    bays = {bay["name"]: bay for bay in layout["parking"]["bays"]}
    return [(*bays[name]["center"], CAR_SIZE) for name in CAR_BAYS] + list(KERB_CARS)


def gap_to_route(points, car) -> float:
    """Smallest distance from a parked car to a route's centreline."""
    x, y, (sx, sy) = car
    best = math.inf
    for a, b in zip(points, points[1:]):
        count = max(1, int(math.dist(a, b) / 0.05))
        for i in range(count + 1):
            px, py = (a[k] + (b[k] - a[k]) * i / count for k in (0, 1))
            best = min(best, math.hypot(max(abs(px - x) - sx / 2, 0.0), max(abs(py - y) - sy / 2, 0.0)))
    return best


def variant_problem(variant, route_name, *, launch_log, movers):
    """Why a run cannot count as a run of ``variant``, or ``None``.

    ``movers`` is the scenario driver's report (``None`` if it left none).
    """
    if variant == "pedestrians":
        if movers is None:
            return "the pedestrian driver left no report"
        if movers["failed_requests"] > MAX_FAILED_REQUEST_SHARE * movers["requests"] or not movers["requests"]:
            return f'{movers["failed_requests"]} of {movers["requests"]} pedestrian moves failed'
        if any(movers["moved_m"].get(name, 0.0) <= 1.0 for name in PEDESTRIAN_PATHS):
            return "a pedestrian did not walk"
    if variant == "gnss_dropout" and f"GNSS dropout zone: {ROUTE_DROPOUT[route_name]}" not in launch_log:
        return "the added dropout zone was never entered by the GNSS gate"
    return None


def met_walker(route_name, movers) -> bool:
    """Whether the pedestrian crossing this route had to wait for the robot."""
    return bool(movers) and movers.get("yielded_s", {}).get(ROUTE_WALKER[route_name], 0.0) > 0.0


def mover_step_overlaps_robot(mover_position, mover_size, robot_pose, margin=ROBOT_OVERLAP_MARGIN_M) -> bool:
    """Whether an axis-aligned mover box overlaps the robot footprint grown by ``margin``."""
    mx, my = mover_position
    sx, sy = mover_size
    rx, ry, yaw = robot_pose
    forward = (math.cos(yaw), math.sin(yaw))
    side = (-forward[1], forward[0])
    offset = (mx - rx, my - ry)
    robot_half = (ROBOT["half_length"] + margin, ROBOT["half_width"] + margin)
    mover_half = (sx / 2, sy / 2)
    for axis in ((1.0, 0.0), (0.0, 1.0), forward, side):
        distance = abs(offset[0] * axis[0] + offset[1] * axis[1])
        mover_radius = mover_half[0] * abs(axis[0]) + mover_half[1] * abs(axis[1])
        robot_radius = (robot_half[0] * abs(forward[0] * axis[0] + forward[1] * axis[1])
                        + robot_half[1] * abs(side[0] * axis[0] + side[1] * axis[1]))
        if distance > mover_radius + robot_radius:
            return False
    return True


def build(layout, variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown campus variant: {variant}")
    models, movers = "", []
    if variant == "parked_cars":
        for index, (x, y, size) in enumerate(cars(layout), 1):
            models += _model(f"parked_car_{index}", [x, y, CAR_HEIGHT / 2], size, CAR_HEIGHT)
    elif variant == "pedestrians":
        for name, path in PEDESTRIAN_PATHS.items():
            models += _model(name, [*path[0], PEDESTRIAN_HEIGHT / 2], PEDESTRIAN_SIZE, PEDESTRIAN_HEIGHT)
            movers.append({"name": name, "route": path, "speed": PEDESTRIAN_SPEED, "z": PEDESTRIAN_HEIGHT / 2,
                           "size": PEDESTRIAN_SIZE, "yield_in": YIELD_IN_M, "yield_out": YIELD_OUT_M})
    elif variant == "gnss_dropout":
        layout = copy.deepcopy(layout)
        layout["gnss_dropout_zones"] += [{"name": name, "polygon": polygon} for name, polygon in EXTRA_DROPOUT]
    return layout, models, movers


def _side(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def crosses(first, second) -> bool:
    """Whether two polylines cross."""
    return any(_side(a, b, c) * _side(a, b, d) < 0 and _side(c, d, a) * _side(c, d, b) < 0
               for a, b in zip(first, first[1:]) for c, d in zip(second, second[1:]))


def evaluation_spec(layout, route_name) -> dict:
    """The shared evaluator's mission description of one campus route."""
    goal = campus_nav.route_points(layout, route_name)[-1]
    target = {"position": goal, "radius": campus_nav.ENTRANCE_RADIUS_M}
    return {"world": layout["name"], "obstacles": [], "ignore_contacts": ["ground"],
            "robot": dict(ROBOT), "time_limit_s": TIME_LIMIT_S, "dock": target,
            "checkpoints": [{"id": campus_nav.ROUTES[route_name][1], "inspect_s": 0.0, **target}]}


def classify(result, *, finished, valid) -> str:
    """``ok``, ``collision``, ``hang`` or ``dropped`` (no usable record, or the variant did not happen).

    ``result`` is the shared evaluator's verdict, or ``None`` if the run produced none. ``valid`` is false
    when the simulator record is incomplete or the variant did not happen.
    """
    if result is None or result["truncated"] or result["aborted"] or not valid:
        return "dropped"
    if result["collisions"]:
        return "collision"
    return "ok" if finished and result["pass"] else "hang"
