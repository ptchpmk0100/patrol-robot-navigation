"""Factory showcase floor (demo video only, never for benchmark numbers).

A 30 x 18 m factory hall drawn as a floor-plan image (floorplan.png, 0.1 m per pixel; one colour per kind of obstacle). The plan is the
single source of the map, the collisions and the evaluator's obstacle list. The looks are added on top and change nothing the stack or the
evaluator sees: primitives and open-source Gazebo Fuel meshes (assets/showcase_assets.json: CC0 and CC-BY only) sit inside the footprint of
their plan box, because the simulated LiDAR sees visuals while the map is made from the boxes.

Zones: storage (two lines of pallet racks), a fenced machine cell with a gate, a heavy press (the keep-out: hazard-striped floor around
it), a packing area (two stations, two pallet stacks), a parked forklift, the dock in the south-west corner.
The robot is the benchmark robot with industrial-AMR looks and a chase camera (showcase_robot); collisions, sensors and drive are untouched.

Run:  python -m patrol_worlds.showcase --out DIR   (writes DIR/showcase/{floorplan.png,world.sdf,world_video.sdf,map.pgm,map.yaml,mission.json})
"""
import argparse, json, math, re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import generated as g

ROOT = Path(__file__).resolve().parents[2]
PX = 0.1                    # metres per pixel of the floor plan
W_M, H_M = 30.0, 18.0
ORIGIN = (-W_M / 2, -H_M / 2)          # world position of the plan's bottom-left corner
T = 0.3                     # wall thickness
PLAN_RGB = {"wall": (0, 0, 0), "fence": (0, 200, 255), "rack": (0, 0, 255), "machine": (0, 160, 0), "bench": (150, 100, 50),
            "station": (255, 140, 0), "stack": (200, 170, 100), "vehicle": (255, 220, 0), "press": (255, 0, 0)}
HEIGHT = {"wall": 1.5, "fence": 1.2, "rack": 3.06, "machine": 2.2, "bench": 0.9, "station": 1.93, "stack": 1.35, "vehicle": 2.15, "press": 2.6}
DOCK_M = (3.0, 3.0)
CHECKPOINTS_M = [(5.9, 14.5), (17.5, 5.0), (26.5, 13.8)]       # storage aisle, machine-cell gate, packing area
FLOOR_RGB = (0.62, 0.64, 0.67)
GROUND_RGB = (0.28, 0.3, 0.34)
# cameras (shared with the overlay renderer): world pose x y z roll pitch yaw, horizontal fov, image size
SPECTATOR = {"pose": (0.0, -20.0, 15.0, 0.0, 0.72, math.pi / 2), "hfov": 1.5, "size": (1280, 720), "topic": "spectator/image"}
CHASE = {"offset": (-2.6, 0.0, 1.5, 0.0, 0.42, 0.0), "hfov": 1.2, "size": (1280, 720), "topic": "chase/image"}
CHASSIS_Z = 0.16

# bounding boxes of the Fuel meshes (measured from the files): size, centre of the footprint in the mesh frame, lowest z
MESH = {
    "Pallet_Rack": {"uri": "model://Pallet_Rack/base_visual.glb", "size": (2.64, 1.52, 3.06), "centre": (0.0, 0.0), "z0": 0.0, "scale": (1.0, 1.0, 1.0)},
    "Forklift": {"uri": "model://Forklift/base_visual.glb", "size": (1.14, 3.17, 2.15), "centre": (0.0, 0.715), "z0": -0.02, "scale": (1.0, 1.0, 1.0)},
    "Packing_Station": {"uri": "model://Packing_Station/base_visual.glb", "size": (0.89, 2.11, 1.93), "centre": (-0.025, 0.005), "z0": 0.0,
                        "scale": (1.0, 1.0, 1.0)},
    "Pallet_Standard": {"uri": "model://Pallet_Standard/base_visual.glb", "size": (1.2, 1.0, 0.15), "centre": (0.0, 0.0), "z0": 0.0, "scale": (1.0, 1.0, 1.0)},
    "Cardboard_box": {"uri": "model://Cardboard_box/meshes/cardboard_box.dae", "size": (0.4, 0.4, 0.4), "centre": (0.0, 0.0), "z0": 0.0,
                      "scale": (1.25931896, 1.007455168, 0.755591376)},
}
CARDBOARD = [(0.72, 0.55, 0.33), (0.66, 0.5, 0.3), (0.78, 0.6, 0.38), (0.84, 0.86, 0.9), (0.62, 0.48, 0.3)]


# ------------------------------------------------------------------ the plan

def draw_plan():
    w, h = round(W_M / PX), round(H_M / PX)
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)

    def r(x0, y0, x1, y1, kind):
        d.rectangle([round(x0 / PX), h - round(y1 / PX), round(x1 / PX) - 1, h - round(y0 / PX) - 1], fill=PLAN_RGB[kind])

    for box in ((0, 0, W_M, T), (0, H_M - T, W_M, H_M), (0, 0, T, H_M), (W_M - T, 0, W_M, H_M)):          # outer walls
        r(*box, "wall")
    for box in ((2.0, 16.0, 9.9, 17.5), (2.0, 11.5, 9.9, 13.0)):                                          # storage: 3 rack bays per line
        r(*box, "rack")
    for box in ((13.0, 6.5, 13.1, 13.0), (21.9, 6.5, 22.0, 13.0), (13.0, 12.9, 22.0, 13.0),               # machine cell fence, gate 2.4 m at the south
                (13.0, 6.5, 16.3, 6.6), (18.7, 6.5, 22.0, 6.6)):
        r(*box, "fence")
    r(15.0, 9.2, 19.0, 11.6, "machine")
    r(14.0, 7.4, 16.0, 8.2, "bench")
    r(24.0, 16.2, 26.1, 17.1, "station")
    r(26.5, 16.2, 28.6, 17.1, "station")
    r(24.0, 9.0, 25.2, 10.0, "stack")
    r(26.0, 9.0, 27.2, 10.0, "stack")
    r(19.5, 2.0, 22.7, 3.1, "vehicle")
    r(24.2, 1.6, 28.2, 4.4, "press")
    return img


def obstacles_from_plan(img):
    """Axis-aligned boxes from the plan: per colour, runs of equal pixels per row, merged with identical runs in the next row."""
    a = np.asarray(img)
    h, w, _ = a.shape
    out = []
    for kind, colour in PLAN_RGB.items():
        mask = np.all(a == colour, axis=2)
        open_runs, boxes = {}, []                          # (x0, x1) -> y_start
        for j in range(h + 1):
            runs = set()
            if j < h:
                i = 0
                while i < w:
                    if mask[j, i]:
                        k = i
                        while k < w and mask[j, k]:
                            k += 1
                        runs.add((i, k))
                        i = k
                    else:
                        i += 1
            for run in list(open_runs):
                if run not in runs:
                    boxes.append((run[0], run[1], open_runs.pop(run), j))
            for run in runs:
                open_runs.setdefault(run, j)
        for n, (x0, x1, y0, y1) in enumerate(sorted(boxes, key=lambda b: (b[2], b[0]))):
            cx = ORIGIN[0] + (x0 + x1) / 2 * PX
            cy = ORIGIN[1] + (h - (y0 + y1) / 2) * PX
            out.append({"name": f"{kind}_{n}", "pose": [round(cx, 3), round(cy, 3), 0.0],
                        "size": [round((x1 - x0) * PX, 3), round((y1 - y0) * PX, 3)], "kind": kind})
    return out


def world():
    img = draw_plan()
    shift = lambda p: [round(ORIGIN[0] + p[0], 3), round(ORIGIN[1] + p[1], 3)]      # noqa: E731
    return {"name": "showcase", "seed": 7, "obstacles": obstacles_from_plan(img), "dock": shift(DOCK_M),
            "checkpoints": [shift(p) for p in CHECKPOINTS_M], "moving_obstacles": [], "corridor_width": 0.0, "clutter_density": 0.0,
            "moving": 0, "plan": img}


# ------------------------------------------------------------------ looks: items inside the footprint of each plan box
# An item is a dict; positions are relative to the centre of the box, z is the height above the floor (centre for primitives, the mesh
# origin for meshes). _visual() turns them into SDF.

def _box(name, c, s, rgb, emis=None, alpha=0.0, yaw=0.0):
    return {"t": "box", "name": name, "c": c, "s": s, "rgb": rgb, "emis": emis, "alpha": alpha, "yaw": yaw}


def _cyl(name, c, r, length, rgb, emis=None):
    return {"t": "cyl", "name": name, "c": c, "r": r, "l": length, "rgb": rgb, "emis": emis}


def _mesh(name, key, x, y, z0, yaw=0.0, scale=None):
    m = MESH[key]
    sc = scale or m["scale"]
    cx, cy = m["centre"][0] * sc[0], m["centre"][1] * sc[1]
    ox = x - (cx * math.cos(yaw) - cy * math.sin(yaw))              # place the footprint centre at (x, y)
    oy = y - (cx * math.sin(yaw) + cy * math.cos(yaw))
    hx, hy = m["size"][0] * sc[0] / 2, m["size"][1] * sc[1] / 2
    fx = abs(math.cos(yaw)) * hx + abs(math.sin(yaw)) * hy
    fy = abs(math.sin(yaw)) * hx + abs(math.cos(yaw)) * hy
    return {"t": "mesh", "name": name, "key": key, "uri": m["uri"], "c": (ox, oy, z0 - m["z0"] * sc[2]), "yaw": yaw, "scale": sc, "fp": (x, y, fx, fy)}


def dress(o):
    """The visual items of one plan box."""
    kind, (sx, sy) = o["kind"], o["size"]
    h = HEIGHT[kind]
    items = []
    if kind == "wall":
        items.append(_box("v", (0, 0, h / 2), (sx, sy, h), (0.74, 0.75, 0.78)))
        items.append(_box("dado", (0, 0, 0.15), (sx + 0.004, sy + 0.004, 0.3), (0.38, 0.4, 0.45)))
    elif kind == "fence":
        items.append(_box("panel", (0, 0, 0.55), (sx, sy, 1.1), (0.1, 0.3, 0.8)))
        items.append(_box("rail", (0, 0, 1.16), (sx + 0.01, sy + 0.01, 0.08), (0.95, 0.8, 0.1)))
    elif kind == "rack":
        along_x = sx >= sy
        length, depth = (sx, sy) if along_x else (sy, sx)
        bays = max(1, round(length / 2.64))
        bay = length / bays
        yaw = 0.0 if along_x else math.pi / 2
        for b in range(bays):
            u = -length / 2 + bay * (b + 0.5)
            x, y = (u, 0.0) if along_x else (0.0, u)
            items.append(_mesh(f"rack{b}", "Pallet_Rack", x, y, 0.0, yaw, (bay / 2.64, depth / 1.52, 1.0)))
            for k in range(3):                                           # solid cargo in the lower bay so the scan matches the map
                w = (bay - 0.3) / 3
                v = u - (bay - 0.3) / 2 + w * (k + 0.5)
                cx, cy = (v, 0.0) if along_x else (0.0, v)
                size = (w - 0.05, depth - 0.3, 1.1) if along_x else (depth - 0.3, w - 0.05, 1.1)
                items.append(_box(f"cargo{b}_{k}", (cx, cy, 0.3 + 0.55), size, CARDBOARD[(b + k) % len(CARDBOARD)]))
                if (b + k) % 3 != 1:                                      # and some in the upper bay
                    size2 = (size[0], size[1], 1.0) if along_x else (size[0], size[1], 1.0)
                    items.append(_box(f"upper{b}_{k}", (cx, cy, 1.55 + 0.5), size2, CARDBOARD[(b + 2 * k + 1) % len(CARDBOARD)]))
    elif kind == "machine":
        items += [_box("base", (0, 0, 0.15), (sx, sy, 0.3), (0.2, 0.2, 0.23)),
                  _box("hazard", (0, 0, 0.34), (sx + 0.004, sy + 0.004, 0.08), (0.95, 0.8, 0.1)),
                  _box("body", (0, 0, 1.3), (sx, sy, 1.76), (0.12, 0.55, 0.22)),
                  _box("top", (0, 0, 2.2 - 0.06), (sx - 0.3, sy - 0.3, 0.12), (0.18, 0.2, 0.22)),
                  _box("window", (0, -sy / 2 - 0.01, 1.35), (sx * 0.6, 0.02, 0.9), (0.55, 0.8, 1.0), alpha=0.45),
                  _box("panel", (sx * 0.38, -sy / 2 - 0.04, 1.2), (0.7, 0.08, 0.6), (0.1, 0.1, 0.12)),
                  _box("screen", (sx * 0.38, -sy / 2 - 0.085, 1.3), (0.5, 0.01, 0.3), (0.3, 0.85, 1.0), emis=(0.2, 0.7, 0.9)),
                  _cyl("beacon", (-sx / 2 + 0.3, 0, 2.2 + 0.1), 0.1, 0.2, (1.0, 0.55, 0.1), emis=(1.0, 0.5, 0.0))]
    elif kind == "bench":
        items += [_box("top", (0, 0, h - 0.03), (sx, sy, 0.06), (0.6, 0.42, 0.24)),
                  _box("body", (0, 0, (h - 0.06) / 2), (sx - 0.1, sy - 0.1, h - 0.06), (0.35, 0.36, 0.4))]
    elif kind == "station":
        yaw = 0.0 if sx < sy else math.pi / 2
        items.append(_mesh("station", "Packing_Station", 0.0, 0.0, 0.0, yaw))
    elif kind == "stack":
        items.append(_mesh("pallet", "Pallet_Standard", 0.0, 0.0, 0.0, 0.0 if sx >= sy else math.pi / 2))
        for layer in range(4):
            for i in (-1, 1):
                for j in (-1, 1):
                    x, y = (i * 0.26, j * 0.21) if sx >= sy else (j * 0.21, i * 0.26)
                    items.append(_mesh(f"carton{layer}{i}{j}", "Cardboard_box", x, y, 0.15 + 0.302 * layer, 0.0 if sx >= sy else math.pi / 2))
    elif kind == "vehicle":
        items.append(_mesh("forklift", "Forklift", 0.0, 0.0, 0.0, math.pi / 2 if sx >= sy else 0.0))
    elif kind == "press":
        items += [_box("body", (0, 0, 0.3 + 1.0), (sx, sy, 2.0), (0.22, 0.3, 0.45)),
                  _box("cap", (0, 0, 2.45), (sx - 0.4, sy - 0.4, 0.3), (0.15, 0.17, 0.2)),
                  _box("beacon_base", (0, 0, 2.62), (0.2, 0.2, 0.05), (0.2, 0.2, 0.2)),
                  _cyl("beacon", (0, 0, 2.62 + 0.14), 0.1, 0.22, (0.95, 0.1, 0.05), emis=(1.0, 0.05, 0.0))]
        n = max(1, round(sx / 0.5))
        for i in range(n):                                              # hazard stripes around the base
            col = (0.95, 0.8, 0.1) if i % 2 == 0 else (0.08, 0.08, 0.08)
            x = -sx / 2 + sx / n * (i + 0.5)
            items.append(_box(f"stripe_s{i}", (x, 0, 0.15), (sx / n + 0.002, sy + 0.004, 0.3), col))
    return items


def _material(rgb, emis=None, alpha=0.0):
    c = " ".join(str(v) for v in rgb)
    e = f"<emissive>{' '.join(str(v) for v in emis)} 1</emissive>" if emis else ""
    return f"<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse><specular>0.05 0.05 0.05 1</specular>{e}</material>"


def _visual(it, name, zbase):
    """SDF of one item; zbase is the height of the model frame above the floor (z of items is relative to the floor)."""
    x, y, z = it["c"]
    pose = f"{round(x, 4)} {round(y, 4)} {round(z - zbase, 4)} 0 0 {round(it['yaw'], 5) if 'yaw' in it else 0}"
    if it["t"] == "mesh":
        sx, sy, sz = it["scale"]
        return (f'        <visual name="{name}"><pose>{pose}</pose><geometry><mesh><uri>{it["uri"]}</uri>'
                f'<scale>{sx} {sy} {sz}</scale></mesh></geometry></visual>\n')
    if it["t"] == "box":
        geom = f'<box><size>{round(it["s"][0], 4)} {round(it["s"][1], 4)} {round(it["s"][2], 4)}</size></box>'
    else:
        geom = f'<cylinder><radius>{it["r"]}</radius><length>{it["l"]}</length></cylinder>'
    tr = f'<transparency>{it["alpha"]}</transparency>' if it.get("alpha") else ""
    return f'        <visual name="{name}"><pose>{pose}</pose><geometry>{geom}</geometry>{_material(it["rgb"], it.get("emis"))}{tr}</visual>\n'


def mesh_footprints(wd):
    """(label, (x, y, half_x, half_y)) in world coordinates of every mesh visual."""
    out = []
    for o in wd["obstacles"]:
        for it in dress(o):
            if it["t"] == "mesh":
                x, y, hx, hy = it["fp"]
                out.append((f'{o["name"]}/{it["name"]}', (o["pose"][0] + x, o["pose"][1] + y, hx, hy)))
    return out


def fuel_dirs_used():
    return {key for key in MESH}


# ------------------------------------------------------------------ the robot: benchmark robot with AMR looks and a chase camera

def _rv(name, geom, pose, rgb, emis=None):
    return f'      <visual name="{name}"><pose>{pose} 0 0 0</pose><geometry>{geom}</geometry>{_material(rgb, emis)}</visual>'


def _b(x, y, z):
    return f"<box><size>{x} {y} {z}</size></box>"


def _c(r, l):
    return f"<cylinder><radius>{r}</radius><length>{l}</length></cylinder>"


def robot_visuals():
    """link name -> [(visual name, sdf, top z in the chassis frame)] ; nothing on the chassis may reach above +0.19 (lidar at +0.35, beams at
    -15 degrees: the body is invisible to the scan), the mast and the lidar housing are inside the lidar's minimum range."""
    chassis = [("skirt", _b(1.0, 0.6, 0.05), "0 0 -0.075", (0.13, 0.13, 0.15), None, -0.05),
               ("body", _b(0.98, 0.58, 0.12), "0 0 0.01", (0.93, 0.94, 0.95), None, 0.07),
               ("stripe", _b(1.002, 0.602, 0.02), "0 0 -0.02", (0.95, 0.45, 0.08), None, -0.01),
               ("deck", _b(0.84, 0.46, 0.02), "0.05 0 0.08", (0.2, 0.21, 0.23), None, 0.09),
               ("inlay", _b(0.6, 0.3, 0.004), "0.05 0 0.092", (0.5, 0.52, 0.55), None, 0.094),
               ("scan_fl", _b(0.07, 0.07, 0.04), "0.465 0.265 0.03", (0.05, 0.05, 0.06), None, 0.05),
               ("scan_fr", _b(0.07, 0.07, 0.04), "0.465 -0.265 0.03", (0.05, 0.05, 0.06), None, 0.05),
               ("scan_rl", _b(0.07, 0.07, 0.04), "-0.465 0.265 0.03", (0.05, 0.05, 0.06), None, 0.05),
               ("scan_rr", _b(0.07, 0.07, 0.04), "-0.465 -0.265 0.03", (0.05, 0.05, 0.06), None, 0.05),
               ("led_front", _b(0.004, 0.44, 0.016), "0.501 0 0.035", (0.2, 0.2, 0.2), (0.3, 0.9, 1.0), 0.043),
               ("led_rear_l", _b(0.004, 0.06, 0.016), "-0.501 0.2 0.035", (0.2, 0.0, 0.0), (1.0, 0.1, 0.05), 0.043),
               ("led_rear_r", _b(0.004, 0.06, 0.016), "-0.501 -0.2 0.035", (0.2, 0.0, 0.0), (1.0, 0.1, 0.05), 0.043),
               ("beacon", _c(0.025, 0.08), "-0.38 0.2 0.13", (0.9, 0.5, 0.1), (1.0, 0.6, 0.1), 0.17),
               ("lidar_mast", _c(0.02, 0.2), "0 0 0.19", (0.12, 0.12, 0.14), None, 0.29)]
    lidar = [("lidar_housing", _c(0.06, 0.07), "0 0 0", (0.1, 0.1, 0.12), None, 0.035),
             ("lidar_cap", _c(0.04, 0.02), "0 0 0.045", (0.55, 0.57, 0.6), None, 0.055)]
    wheel = [("tyre", _c(0.15, 0.08), "0 0 0", (0.08, 0.08, 0.09), None, 0.0), ("hub", _c(0.08, 0.082), "0 0 0", (0.6, 0.6, 0.62), None, 0.0)]
    caster = [("ball", f"<sphere><radius>0.05</radius></sphere>", "0 0 0", (0.2, 0.2, 0.2), None, 0.0)]
    return {"chassis": chassis, "lidar_link": lidar, "left_wheel": wheel, "right_wheel": wheel, "caster": caster}


def robot_visual_tops():
    return [(f"chassis:{n}" if not n.startswith("lidar") else n, top) for n, _, _, _, _, top in robot_visuals()["chassis"]]


def showcase_robot(model_sdf, pose):
    """The robot model with the looks of an industrial AMR and a chase camera; every other element is copied unchanged."""
    vis = robot_visuals()
    order = ["chassis", "lidar_link", "left_wheel", "right_wheel", "caster"]
    parts = re.split(r'(\s*<visual name="v">.*?</visual>)', model_sdf, flags=re.S)
    assert len(parts) == 2 * len(order) + 1, "the benchmark robot model changed: its five plain visuals were expected"
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            out.append(part)
        else:
            out.append("\n" + "\n".join(_rv(n, geom, p, rgb, em) for n, geom, p, rgb, em, _ in vis[order[i // 2]]))
    text = "".join(out)
    cam = (f'      <sensor name="chase_camera" type="camera">\n        <pose>{" ".join(str(v) for v in CHASE["offset"])}</pose>\n'
           f'        <always_on>true</always_on>\n        <update_rate>15</update_rate>\n        <topic>{CHASE["topic"]}</topic>\n'
           f'        <camera><horizontal_fov>{CHASE["hfov"]}</horizontal_fov><image><width>{CHASE["size"][0]}</width><height>{CHASE["size"][1]}</height>'
           f'<format>R8G8B8</format></image><clip><near>0.1</near><far>80</far></clip></camera>\n      </sensor>\n')
    k = text.index("</link>")                                      # end of the chassis link
    text = text[:k] + cam + "    " + text[k:]
    return text.replace("<pose>0 0 0.16 0 0 0</pose>", f"<pose>{pose}</pose>", 1)


# ------------------------------------------------------------------ world, map, mission

def floor_markings():
    """Flat decals on the floor (4 mm): (cx, cy, sx, sy, rgb) in plan metres. Below the scan's height filter, so the LiDAR never sees them."""
    yellow, black, green = (0.95, 0.8, 0.1), (0.08, 0.08, 0.08), (0.2, 0.65, 0.3)
    out = []
    x0, y0, x1, y1 = 11.8, 5.5, 23.2, 14.0                           # pedestrian line around the machine cell
    for cx, cy, sx, sy in ((0.5 * (x0 + x1), y0, x1 - x0, 0.12), (0.5 * (x0 + x1), y1, x1 - x0, 0.12), (x0, 0.5 * (y0 + y1), 0.12, y1 - y0),
                           (x1, 0.5 * (y0 + y1), 0.12, y1 - y0)):
        out.append((cx, cy, sx, sy, yellow))
    for y in (13.5, 15.5):                                           # aisle edges along the racks
        out.append((5.95, y, 8.9, 0.12, yellow))
    out.append((DOCK_M[0], DOCK_M[1], 1.6, 1.1, green))              # the dock
    out.append((DOCK_M[0], DOCK_M[1], 1.7, 0.08, (1, 1, 1)))
    px0, px1 = 23.6, 28.8                                            # hazard band around the press (the keep-out), 0.6 m wide
    for i in range(int((px1 - px0) / 0.5)):
        col = yellow if i % 2 == 0 else black
        x = px0 + 0.25 + 0.5 * i
        out.append((x, 1.3, 0.5, 0.6, col))
        out.append((x, 4.7, 0.5, 0.6, col))
    for i in range(int((4.4 - 1.6) / 0.5)):
        col = yellow if i % 2 == 0 else black
        y = 1.6 + 0.25 + 0.5 * i
        out.append((23.9, y, 0.6, 0.5, col))
        out.append((28.5, y, 0.6, 0.5, col))
    return out


def sdf(wd, camera=False):
    base = g.sdf({**wd, "obstacles": []})
    models = ""
    for o in wd["obstacles"]:
        h = HEIGHT[o["kind"]]
        vis = "".join(_visual(it, f"{it['name']}", h / 2) for it in dress(o))
        models += (f'    <model name="{o["name"]}">\n      <static>true</static>\n      <pose>{o["pose"][0]} {o["pose"][1]} {h / 2} 0 0 0</pose>\n'
                   f'      <link name="link">\n        <collision name="c"><geometry><box><size>{o["size"][0]} {o["size"][1]} {h}</size></box></geometry></collision>\n'
                   f'{vis}      </link>\n    </model>\n')
    marks = "".join(f'        <visual name="m{i}"><pose>{round(ORIGIN[0] + cx, 3)} {round(ORIGIN[1] + cy, 3)} 0.022 0 0 0</pose><geometry><box><size>{sx} {sy} 0.004</size></box></geometry>'
                    f'{_material(rgb)}</visual>\n' for i, (cx, cy, sx, sy, rgb) in enumerate(floor_markings()))
    slab = f'        <visual name="slab"><pose>0 0 0.01 0 0 0</pose><geometry><box><size>{W_M} {H_M} 0.02</size></box></geometry>{_material(FLOOR_RGB)}</visual>\n'
    marks = slab + marks
    models += f'    <model name="floor_markings">\n      <static>true</static>\n      <link name="link">\n{marks}      </link>\n    </model>\n'
    # look only (physics and LiDAR do not care): light, ambient light, a mid-grey floor
    base = base.replace('<light type="directional" name="sun"><direction>-0.5 0.1 -0.9</direction></light>',
                        '<scene><ambient>0.65 0.65 0.65 1</ambient><background>0.75 0.82 0.9 1</background><shadows>false</shadows></scene>\n'
                        '    <light type="directional" name="sun"><cast_shadows>false</cast_shadows><diffuse>0.9 0.9 0.85 1</diffuse>'
                        '<specular>0.05 0.05 0.05 1</specular><direction>-0.3 0.2 -0.9</direction></light>')
    base = base.replace('<visual name="v"><geometry><plane><normal>0 0 1</normal><size>80 80</size></plane></geometry></visual>',
                        f'<visual name="v"><geometry><plane><normal>0 0 1</normal><size>80 80</size></plane></geometry>{_material(GROUND_RGB)}</visual>')
    m = re.search(r"    <include><uri>model://patrol_bot</uri><pose>(.*?)</pose></include>", base)
    robot_sdf = (ROOT / "ros2_ws/src/patrol_sim/models/patrol_bot/model.sdf").read_text()
    robot = showcase_robot(robot_sdf, m.group(1)).split("<model", 1)[1].rsplit("</model>", 1)[0]
    robot = "    <model" + robot + "</model>"
    base = base.replace(m.group(0), models + (_spectator() if camera else "") + robot)
    return base


def _spectator():
    p = " ".join(str(v) for v in SPECTATOR["pose"])
    return (f'    <model name="spectator">\n      <static>true</static>\n      <pose>{p}</pose>\n      <link name="link">\n        <sensor name="camera" type="camera">\n'
            f'          <always_on>true</always_on>\n          <update_rate>15</update_rate>\n          <topic>{SPECTATOR["topic"]}</topic>\n          <camera>\n'
            f'            <horizontal_fov>{SPECTATOR["hfov"]}</horizontal_fov>\n            <image><width>{SPECTATOR["size"][0]}</width><height>{SPECTATOR["size"][1]}</height><format>R8G8B8</format></image>\n'
            f'            <clip><near>0.5</near><far>80</far></clip>\n          </camera>\n        </sensor>\n      </link>\n    </model>\n')


def pgm(wd):
    origin, size = g.map_geometry(wd)
    occ = g._grid(wd["obstacles"], origin, size, g.MAP_RES)
    return f"P5\n{size[0]} {size[1]}\n255\n".encode() + np.where(occ, 0, 254).astype(np.uint8).tobytes()


def write_world(out):
    wd = world()
    d = Path(out) / "showcase"
    d.mkdir(parents=True, exist_ok=True)
    wd["plan"].save(d / "floorplan.png")
    (d / "world.sdf").write_text(sdf(wd))
    (d / "world_video.sdf").write_text(sdf(wd, camera=True))          # the same floor with a spectator camera, for the demo video only
    (d / "map.pgm").write_bytes(pgm(wd))
    (d / "map.yaml").write_text(g.map_yaml(wd))
    (d / "mission.json").write_text(json.dumps(g.spec({k: v for k, v in wd.items() if k != "plan"}), indent=1, sort_keys=True) + "\n")
    return d


def check_frames(paths, min_frames=10, samples=10, min_brightness=40.0, min_changed_px=50):
    """Problems (empty = fine) with the camera frames of a demo video: too few frames, a scene too dark to see, or a picture in which
    nothing moves. The first recording passed a check of frame count and file size although it was nearly black."""
    paths = sorted(paths)
    if len(paths) < min_frames:
        return [f"only {len(paths)} frames (at least {min_frames} wanted)"]
    pick = [paths[round(i * (len(paths) - 1) / (samples - 1))] for i in range(samples)]
    imgs = [np.asarray(Image.open(p).convert("RGB")).astype(int) for p in pick]
    problems = []
    bright = float(np.mean([im.mean() for im in imgs]))
    if bright < min_brightness:
        problems.append(f"the scene is too dark (mean brightness {bright:.0f} of 255, at least {min_brightness:.0f} wanted)")
    changed = [int((np.abs(a - b).max(axis=2) > 40).sum()) for a, b in zip(imgs, imgs[1:])]
    if sum(c >= min_changed_px for c in changed) < len(changed) / 2:
        problems.append(f"nothing moves: between sampled frames only {changed} pixels change")
    return problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    print(write_world(ap.parse_args().out))
