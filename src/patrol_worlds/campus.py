"""Draft outdoor campus world built from one reviewable layout data file.

Public interface: ``load_layout()`` reads the data and ``build_world()`` returns
the complete SDF text plus drawing/checking metadata. Geometry details remain
inside this module so callers do not have to reproduce them.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path

from patrol_gnss.core import GNSS_HORIZONTAL_NOISE_M, metres_to_degrees


LAYOUT_FILE = Path(__file__).with_name("campus_layout.json")
ROBOT_MODEL_FILE = Path(__file__).resolve().parents[2] / "ros2_ws/src/patrol_sim/models/patrol_bot/model.sdf"


@dataclass(frozen=True)
class CampusWorld:
    sdf: str
    metadata: dict


def load_layout(path: str | Path = LAYOUT_FILE) -> dict:
    """Return an independent copy of the campus layout data."""
    data = json.loads(Path(path).read_text())
    _validate_layout(data)
    return data


def _validate_rectangle(name, polygon):
    if len(polygon) != 4:
        raise ValueError(f"{name} polygon must be a rectangle")
    xs, ys = sorted({point[0] for point in polygon}), sorted({point[1] for point in polygon})
    expected = {(x, y) for x in xs for y in ys}
    if len(xs) != 2 or len(ys) != 2 or {tuple(point) for point in polygon} != expected:
        raise ValueError(f"{name} polygon must be an axis-aligned rectangle")


def _validate_layout(data):
    for keepout in [*data["lawns"], data["pond"]]:
        _validate_rectangle(keepout["name"], keepout["polygon"])


def _rect_polygon(rect):
    x, y, w, h = rect
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def _box_model(name, pose, size, colour, collision=True):
    p = " ".join(f"{v:.8g}" for v in pose)
    s = " ".join(f"{v:.8g}" for v in size)
    rgb = " ".join(f"{v:.4g}" for v in colour)
    coll = (f'        <collision name="surface"><geometry><box><size>{s}</size></box></geometry>'
            '<surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction></surface></collision>\n') if collision else ""
    return (f'    <model name="{name}">\n      <static>true</static>\n      <pose>{p}</pose>\n      <link name="link">\n'
            f'{coll}        <visual name="visual"><geometry><box><size>{s}</size></box></geometry>'
            f'<material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse></material></visual>\n'
            '      </link>\n    </model>')


def _cylinder_visual(name, position, radius, height, colour):
    rgb = " ".join(str(v) for v in colour)
    return (f'    <model name="{name}"><static>true</static><pose>{position[0]} {position[1]} {height / 2} 0 0 0</pose>'
            f'<link name="link"><visual name="visual"><geometry><cylinder><radius>{radius}</radius><length>{height}</length></cylinder></geometry>'
            f'<material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse></material></visual></link></model>')


def _polygon_visual(name, polygon, z, colour):
    """Represent a validated rectangular keep-out as one visual box."""
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    return _box_model(name, [cx, cy, z / 2, 0, 0, 0], [max(xs) - min(xs), max(ys) - min(ys), z], colour, collision=False)


def _ramp_geometry(ramp):
    x0, y0 = ramp["start"]
    run, rise = ramp["run"], ramp["rise"]
    top, width, thick = ramp["top_length"], ramp["width"], ramp["thickness"]
    angle = math.atan2(rise, run)
    length = math.hypot(run, rise)
    z_slope = rise / 2 - thick * math.cos(angle) / 2
    return [
        {"name": "campus_ramp_up", "pose": [x0 + run / 2, y0, z_slope, 0, -angle, 0], "size": [length, width, thick]},
        {"name": "campus_ramp_top", "pose": [x0 + run + top / 2, y0, rise - thick / 2, 0, 0, 0], "size": [top, width, thick]},
        {"name": "campus_ramp_down", "pose": [x0 + run + top + run / 2, y0, z_slope, 0, angle, 0], "size": [length, width, thick]},
    ]


def _replace_once(text, marker, replacement):
    if marker not in text:
        raise ValueError(f"shared robot model no longer contains {marker!r}")
    return text.replace(marker, replacement, 1)


def _campus_robot_model(spawn):
    """Inline the shared robot with one campus-only NavSat sensor added."""
    model = ROBOT_MODEL_FILE.read_text()
    body = model.split('<model name="patrol_bot">', 1)[1].rsplit("</model>", 1)[0]
    body = _replace_once(body, "<pose>0 0 0.16 0 0 0</pose>",
                         f"<pose>{spawn[0]} {spawn[1]} 0.16 0 0 {spawn[2]}</pose>")
    body = _replace_once(body, "<inertial><mass>10</mass>",
                         "<inertial><pose>0.10 0 0 0 0 0</pose><mass>10</mass>")
    noise = f"{metres_to_degrees(GNSS_HORIZONTAL_NOISE_M):.15e}"
    sensor = f'''      <sensor name="campus_gnss" type="navsat">
        <always_on>true</always_on>
        <update_rate>5</update_rate>
        <topic>/gnss/raw</topic>
        <gz_frame_id>base_link</gz_frame_id>
        <navsat><position_sensing><horizontal><noise type="gaussian"><mean>0</mean><stddev>{noise}</stddev></noise></horizontal></position_sensing></navsat>
      </sensor>
'''
    body = _replace_once(body, "    </link>", sensor + "    </link>")
    return f'    <model name="patrol_bot">{body}</model>'


def build_world(layout: dict | None = None, *, mutant: bool = False) -> CampusWorld:
    """Build deterministic Gazebo SDF and normalized metadata from a layout."""
    data = copy.deepcopy(layout if layout is not None else load_layout())
    _validate_layout(data)
    models, footprints = [], []

    for building in data["buildings"]:
        x, y = building["center"]
        sx, sy = building["size"]
        h = building["height"]
        models.append(_box_model(building["name"], [x, y, h / 2, 0, 0, 0], [sx, sy, h], building["color"]))
        footprints.append({"name": building["name"], "kind": "building",
                           "polygon": _rect_polygon([x - sx / 2, y - sy / 2, sx, sy])})

    paved = []
    for path in data["paved_paths"]:
        polygon = _rect_polygon(path["rect"])
        paved.append({"name": path["name"], "polygon": polygon})
        footprints.append({"name": path["name"], "kind": "paved", "polygon": polygon})
        if path["name"] != "ramp_route":
            x, y, w, h = path["rect"]
            models.append(_box_model(f'path_{path["name"]}', [x + w / 2, y + h / 2, 0.006, 0, 0, 0],
                                     [w, h, 0.012], [0.55, 0.55, 0.52], collision=False))

    ramps = _ramp_geometry(data["ramp"])
    for ramp in ramps:
        models.append(_box_model(ramp["name"], ramp["pose"], ramp["size"], [0.5, 0.5, 0.48]))

    parking = data["parking"]
    px, py, pw, ph = parking["rect"]
    models.append(_box_model("parking_surface", [px + pw / 2, py + ph / 2, 0.007, 0, 0, 0],
                             [pw, ph, 0.014], [0.42, 0.43, 0.44], collision=False))
    footprints.append({"name": parking["name"], "kind": "parking", "polygon": _rect_polygon(parking["rect"])})
    for i, bay in enumerate(parking["bays"]):
        bx, by = bay["center"]
        bw, bh = bay["size"]
        if i:
            models.append(_box_model(f'parking_stripe_{i}', [bx - bw / 2, by, 0.016, 0, 0, 0],
                                     [parking["stripe_width"], bh, 0.008], [0.95, 0.95, 0.9], collision=False))

    keepouts = []
    for lawn in data["lawns"]:
        keepouts.append({"name": lawn["name"], "kind": "lawn", "polygon": lawn["polygon"]})
        footprints.append({"name": lawn["name"], "kind": "lawn", "polygon": lawn["polygon"]})
        models.append(_polygon_visual(lawn["name"], lawn["polygon"], 0.01, [0.22, 0.55, 0.2]))
    pond = data["pond"]
    keepouts.append({"name": pond["name"], "kind": "pond", "polygon": pond["polygon"]})
    footprints.append({"name": pond["name"], "kind": "pond", "polygon": pond["polygon"]})
    models.append(_polygon_visual(pond["name"], pond["polygon"], 0.008, [0.16, 0.48, 0.78]))

    marker = data["entrance_marker"]
    for entrance in data["entrances"]:
        models.append(_cylinder_visual(f'entrance_{entrance["name"]}', entrance["position"], marker["radius"], marker["height"], [0.95, 0.65, 0.1]))

    if mutant:
        wall = data["mutant_wall"]
        models.append(_box_model(wall["name"], [*wall["center"], 0, 0, 0], wall["size"], [0.85, 0.08, 0.08]))

    coords = data["spherical_coordinates"]
    sx, sy, syaw = data["robot_spawn"]
    xmin, ymin, xmax, ymax = data["bounds"]
    sdf = f'''<?xml version="1.0"?>
<sdf version="1.9">
  <world name="{data["name"]}">
    <physics name="4ms" type="dart"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"><dynamic_pose_hz>250</dynamic_pose_hz></plugin>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <latitude_deg>{coords["latitude_deg"]}</latitude_deg><longitude_deg>{coords["longitude_deg"]}</longitude_deg>
      <elevation>{coords["elevation_m"]}</elevation><heading_deg>{coords["heading_deg"]}</heading_deg>
    </spherical_coordinates>
    <light type="directional" name="sun"><direction>-0.4 0.2 -0.9</direction></light>
    <model name="ground"><static>true</static><pose>{(xmin + xmax) / 2} {(ymin + ymax) / 2} 0 0 0 0</pose><link name="link">
      <collision name="surface"><geometry><plane><normal>0 0 1</normal><size>{xmax - xmin} {ymax - ymin}</size></plane></geometry></collision>
      <visual name="visual"><geometry><plane><normal>0 0 1</normal><size>{xmax - xmin} {ymax - ymin}</size></plane></geometry>
      <material><ambient>0.68 0.66 0.58 1</ambient><diffuse>0.68 0.66 0.58 1</diffuse></material></visual></link></model>
{chr(10).join(models)}
{_campus_robot_model((sx, sy, syaw))}
  </world>
</sdf>
'''
    metadata = {
        "name": data["name"], "bounds": data["bounds"], "coordinate_frame": coords["frame"],
        "spherical_coordinates": coords, "robot_spawn": data["robot_spawn"],
        "buildings": [{"name": b["name"], "polygon": _rect_polygon([b["center"][0] - b["size"][0] / 2,
                                                                         b["center"][1] - b["size"][1] / 2,
                                                                         *b["size"]])} for b in data["buildings"]],
        "entrances": data["entrances"], "paved_areas": paved, "ramp_surfaces": ramps,
        "keepouts": keepouts, "gnss_dropout_zones": data["gnss_dropout_zones"],
        "planned_routes": data["planned_routes"], "footprints": footprints,
        "parking": {"name": parking["name"], "polygon": _rect_polygon(parking["rect"]),
                    "bays": [{**bay, "width": bay["size"][0]} for bay in parking["bays"]]},
    }
    return CampusWorld(sdf=sdf, metadata=metadata)
