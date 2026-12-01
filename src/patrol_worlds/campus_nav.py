"""What the campus GPS routes need: costmap grids, waypoints and the pass rules.

The map frame is the world frame (ENU), because the NavSat datum is the world origin.
Pass rules, fixed before the first route run:
  * no part of the footprint enters a lawn or the pond,
  * no contact with anything but the ground (the routes avoid the ramp, so it counts too),
  * a complete record: the drive starts at the first entrance with no pose gap and contact data throughout,
  * the robot comes within ``ENTRANCE_RADIUS_M`` of the destination entrance (proposed, not yet owner-approved).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from patrol_gnss.core import METRES_PER_DEGREE, point_in_polygon
from patrol_worlds.campus import _rect_polygon
from patrol_worlds.generated import ROBOT

FREE = 0
UNPAVED = 60            # passable, but the planner prefers paving
LETHAL = 100
RESOLUTION_M = 0.1
ENTRANCE_RADIUS_M = 1.5
HALF_LENGTH_M, HALF_WIDTH_M = ROBOT["half_length"], ROBOT["half_width"]
KEEPOUT_MARGIN_M = 0.5      # the keep-out filter is applied after inflation, so the mask carries its own margin
MAX_POSE_GAP_S = 0.5
MAX_CONTACT_GAP_S = 1.0
CONTACT_EPISODE_GAP_S = 0.2
RAMP_SURFACES = ("campus_ramp_up", "campus_ramp_top", "campus_ramp_down")
ROLLING_LINKS = ("::left_wheel::", "::right_wheel::", "::caster::")
# Bare ground either side of the pond: the straight line between them is empty in the static map,
# so only the keep-out filter makes a planned path go round.
PROBE_ENDS = ((-8.0, 15.0), (8.0, 15.0))
# name -> (start entrance, destination entrance, waypoints on the way)
ROUTES = {
    "north": ("science_south", "library_south", [[0.0, 7.75]]),
    "south": ("administration_north", "engineering_north", [[0.0, -8.25]]),
    "west_spine": ("science_south", "administration_north", [[-22.0, 0.0]]),
}


@dataclass
class Grid:
    """A row-major occupancy grid with its lower-left corner at ``origin``."""

    origin: tuple
    width: int
    height: int
    cells: bytearray

    def value_at(self, x, y):
        col = int((x - self.origin[0]) / RESOLUTION_M)
        row = int((y - self.origin[1]) / RESOLUTION_M)
        return self.cells[row * self.width + col]

    def paint(self, polygon, value):
        xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
        for col in range(max(0, int((min(xs) - self.origin[0]) / RESOLUTION_M)),
                         min(self.width, int((max(xs) - self.origin[0]) / RESOLUTION_M) + 1)):
            for row in range(max(0, int((min(ys) - self.origin[1]) / RESOLUTION_M)),
                             min(self.height, int((max(ys) - self.origin[1]) / RESOLUTION_M) + 1)):
                centre = (self.origin[0] + (col + 0.5) * RESOLUTION_M, self.origin[1] + (row + 0.5) * RESOLUTION_M)
                if point_in_polygon(centre, polygon):
                    self.cells[row * self.width + col] = value

    def write(self, folder: Path, name: str) -> Path:
        """Write a map_server PGM and YAML in ``scale`` mode, so values 0..100 survive."""
        pixels = bytearray()
        for row in reversed(range(self.height)):
            pixels.extend(254 - round(254 * value / 100)
                          for value in self.cells[row * self.width:(row + 1) * self.width])
        (folder / f"{name}.pgm").write_bytes(f"P5\n{self.width} {self.height}\n255\n".encode() + bytes(pixels))
        yaml_path = folder / f"{name}.yaml"
        yaml_path.write_text(f"image: {name}.pgm\nmode: scale\nresolution: {RESOLUTION_M}\n"
                             f"origin: [{self.origin[0]}, {self.origin[1]}, 0.0]\nnegate: 0\n"
                             "occupied_thresh: 0.999\nfree_thresh: 0.01\n")
        return yaml_path


def _grid(layout, fill):
    xmin, ymin, xmax, ymax = layout["bounds"]
    width, height = round((xmax - xmin) / RESOLUTION_M), round((ymax - ymin) / RESOLUTION_M)
    return Grid((xmin, ymin), width, height, bytearray([fill]) * (width * height))


def ramp_rect(layout):
    """The ramp's ground rectangle as ``[x, y, length, width]``."""
    ramp = layout["ramp"]
    x0, y0 = ramp["start"]
    return [x0, y0 - ramp["width"] / 2, 2 * ramp["run"] + ramp["top_length"], ramp["width"]]


def static_grid(layout, ramp_drivable=False) -> Grid:
    """Obstacles: buildings, and the ramp (or only its two side edges when it may be crossed)."""
    grid = _grid(layout, FREE)
    for building in layout["buildings"]:
        (x, y), (w, h) = building["center"], building["size"]
        grid.paint(_rect_polygon([x - w / 2, y - h / 2, w, h]), LETHAL)
    x, y, length, width = ramp_rect(layout)
    if ramp_drivable:
        for edge_y in (y - RESOLUTION_M, y + width):
            grid.paint(_rect_polygon([x, edge_y, length, RESOLUTION_M]), LETHAL)
    else:
        grid.paint(_rect_polygon([x, y, length, width]), LETHAL)
    return grid


def keepouts(layout) -> dict:
    return {zone["name"]: zone["polygon"] for zone in [*layout["lawns"], layout["pond"]]}


def _grown(polygon, margin):
    """An axis-aligned keep-out rectangle widened by ``margin`` on every side."""
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    return _rect_polygon([min(xs) - margin, min(ys) - margin,
                          max(xs) - min(xs) + 2 * margin, max(ys) - min(ys) + 2 * margin])


def keepout_grid(layout) -> Grid:
    """Lawns and pond forbidden, bare ground discouraged, paths and parking free."""
    grid = _grid(layout, UNPAVED)
    for path in [*layout["paved_paths"], layout["parking"]]:
        grid.paint(_rect_polygon(path["rect"]), FREE)
    for polygon in keepouts(layout).values():
        grid.paint(_grown(polygon, KEEPOUT_MARGIN_M), LETHAL)
    return grid


def route_points(layout, name):
    """World positions of one route: start entrance, waypoints, destination entrance."""
    entrances = {e["name"]: e["position"] for e in layout["entrances"]}
    start, goal, via = ROUTES[name]
    return [entrances[start], *via, entrances[goal]]


def world_to_geodetic(x, y, coordinates):
    latitude0 = float(coordinates["latitude_deg"])
    heading = math.radians(float(coordinates["heading_deg"]))
    east = x * math.cos(heading) - y * math.sin(heading)
    north = x * math.sin(heading) + y * math.cos(heading)
    return (latitude0 + north / METRES_PER_DEGREE,
            float(coordinates["longitude_deg"]) + east / (METRES_PER_DEGREE * math.cos(math.radians(latitude0))))


def _footprint_points(pose, step=0.05):
    """A grid of points covering the robot footprint at ``(x, y, yaw)``."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    along = [-HALF_LENGTH_M + i * step for i in range(int(2 * HALF_LENGTH_M / step))] + [HALF_LENGTH_M]
    across = [-HALF_WIDTH_M + i * step for i in range(int(2 * HALF_WIDTH_M / step))] + [HALF_WIDTH_M]
    return [(x + a * c - b * s, y + a * s + b * c) for a in along for b in across]


def footprint_in(pose, polygon) -> bool:
    """Whether any point of the robot footprint at ``(x, y, yaw)`` lies in the polygon."""
    x, y, _yaw = pose
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    reach = math.hypot(HALF_LENGTH_M, HALF_WIDTH_M)
    if not (min(xs) - reach <= x <= max(xs) + reach and min(ys) - reach <= y <= max(ys) + reach):
        return False
    return any(point_in_polygon(point, polygon) for point in _footprint_points(pose))


def count_collisions(contacts, ramp_drivable=False):
    """Contact episodes between the robot and anything but the ground: ``(count, partners)``.

    With ``ramp_drivable`` the ramp's surfaces are ground for the wheels and caster, not for the chassis.
    """
    last, episodes, partners = {}, 0, []
    for row in sorted(contacts, key=lambda r: r["t"]):
        if "patrol_bot" not in row["entities"]:
            continue
        for other in row["entities"]:
            if other in ("patrol_bot", "ground"):
                continue
            if ramp_drivable and other in RAMP_SURFACES and any(
                    link in name for name in row.get("collisions", []) for link in ROLLING_LINKS):
                continue
            if other not in last or row["t"] - last[other] > CONTACT_EPISODE_GAP_S:
                episodes += 1
            last[other] = row["t"]
            if other not in partners:
                partners.append(other)
    return episodes, partners


def record_problems(start, record) -> list:
    """Reasons the simulator record cannot support a pass.

    ``record`` is ``{"complete": bool, "poses": [...], "contacts": [...]}``; ``start`` is where the drive began.
    """
    poses, contacts = record["poses"], record["contacts"]
    problems = [] if record["complete"] else ["the recorder did not finish its record"]
    if not poses:
        return problems + ["no poses were recorded"]
    if math.dist((poses[0]["x"], poses[0]["y"]), start) > 0.5:
        problems.append("the record does not begin at the route's start entrance")
    if any(b["t"] - a["t"] > MAX_POSE_GAP_S for a, b in zip(poses, poses[1:])):
        problems.append("the pose record has a gap")
    times = [poses[0]["t"], *sorted(c["t"] for c in contacts), poses[-1]["t"]]
    if not contacts or any(b - a > MAX_CONTACT_GAP_S for a, b in zip(times, times[1:])):
        problems.append("contact data does not cover the drive, so collisions could be missed")
    return problems


def judge_route(layout, name, samples, collisions, partners) -> dict:
    """Apply the pass rules to one drive's simulator poses and contact count."""
    failures = []
    if not samples:
        failures.append("no poses were recorded")
    entered = sorted(zone for zone, polygon in keepouts(layout).items()
                     if any(footprint_in((s["x"], s["y"], s["yaw"]), polygon) for s in samples))
    if entered:
        failures.append("keep-out violation: " + ", ".join(entered))
    if collisions:
        failures.append(f"{collisions} collision(s) with {', '.join(partners)}")
    goal = route_points(layout, name)[-1]
    if not any(math.dist((s["x"], s["y"]), goal) <= ENTRANCE_RADIUS_M for s in samples):
        failures.append(f"missed entrance {ROUTES[name][1]} (never within {ENTRANCE_RADIUS_M} m)")
    return {"pass": not failures, "failures": failures}


def lethal_cells(costmap, rect):
    """``(cells covered, lethal cells)`` of an occupancy-grid costmap inside ``[x, y, width, height]``."""
    x0, y0, w, h = rect
    resolution, (ox, oy) = costmap["resolution"], costmap["origin"]
    covered = lethal = 0
    for row in range(max(0, int((y0 - oy) / resolution)), costmap["height"]):
        y = oy + (row + 0.5) * resolution
        if y > y0 + h:
            break
        for col in range(max(0, int((x0 - ox) / resolution)), costmap["width"]):
            x = ox + (col + 0.5) * resolution
            if x > x0 + w:
                break
            if x >= x0 and y >= y0:
                covered += 1
                lethal += costmap["data"][row * costmap["width"] + col] >= 100
    return covered, lethal


def probe_path_problems(layout, path) -> list:
    """Judge the planner's answer for ``PROBE_ENDS``: it must arrive without entering a keep-out."""
    if not path or math.dist(path[-1], PROBE_ENDS[1]) > 1.0:
        return ["planner returned no complete path for the keep-out probe"]
    points = []
    for a, b in zip(path, path[1:]):
        count = max(1, int(math.dist(a, b) / RESOLUTION_M))
        points.extend((a[0] + (b[0] - a[0]) * i / count, a[1] + (b[1] - a[1]) * i / count) for i in range(count + 1))
    entered = sorted(name for name, polygon in keepouts(layout).items()
                     if any(point_in_polygon(point, _grown(polygon, HALF_WIDTH_M)) for point in points))
    return ["planned path comes within half a robot width of keep-out: " + ", ".join(entered)] if entered else []


def off_paving_fraction(layout, samples) -> float:
    """Share of poses with any part of the footprint off paving and parking (reported, not a pass rule)."""
    paved = [_rect_polygon(area["rect"]) for area in [*layout["paved_paths"], layout["parking"]]]

    def on_paving(point):
        return any(point_in_polygon(point, polygon) for polygon in paved)

    # A coarse footprint grid is enough: only an edge hanging over the path matters.
    off = sum(not all(on_paving(p) for p in _footprint_points((s["x"], s["y"], s["yaw"]), step=0.13))
              for s in samples)
    return off / len(samples) if samples else 0.0
