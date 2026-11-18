"""Indoor showcase floor (ticket 25): one hand-built floor for the demo video, never for benchmark numbers.

Modelled on the description of the indoor reference picture: a server room with rows of cabinets, a central hall with a round table, and a
stairs room whose staircase is a keep-out. The layout is drawn as a floor-plan image (floorplan.png, 0.1 m per pixel: black = wall,
blue = server cabinet, red = stairs / keep-out, white = free) and the obstacles are read back from that image, so the plan is the single
source of the walls. The round table is a cylinder listed in code (the evaluator and the map use its bounding square / true circle).
Run:  python -m patrol_worlds.showcase --out DIR   (writes DIR/showcase/{floorplan.png,world.sdf,map.pgm,map.yaml,mission.json})
"""
import argparse, json, math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import generated as g

PX = 0.1                    # metres per pixel of the floor plan
W_M, H_M = 22.0, 14.0
ORIGIN = (-W_M / 2, -H_M / 2)          # world position of the plan's bottom-left corner
WALL, CAB, STAIRS = (0, 0, 0), (0, 0, 255), (255, 0, 0)
TABLE = {"name": "table", "centre_m": (11.0, 7.0), "radius": 0.9, "height": 0.75}
DOCK_M = (9.0, 2.0)
CHECKPOINTS_M = [(2.9, 7.0), (11.0, 11.5), (17.5, 9.0)]       # server aisle, hall north of the table, stairs landing


def draw_plan():
    w, h = round(W_M / PX), round(H_M / PX)
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    r = lambda x0, y0, x1, y1, c: d.rectangle([round(x0 / PX), h - round(y1 / PX), round(x1 / PX) - 1, h - round(y0 / PX) - 1], fill=c)   # noqa: E731
    t = 0.2
    for box in ((0, 0, W_M, t), (0, H_M - t, W_M, H_M), (0, 0, t, H_M), (W_M - t, 0, W_M, H_M)):          # outer walls
        r(*box, WALL)
    for x in (7.0, 15.0):                                                                              # room walls with 1.6 m doors at y 6.2 to 7.8
        r(x - t / 2, 0, x + t / 2, 6.2, WALL)
        r(x - t / 2, 7.8, x + t / 2, H_M, WALL)
    for x0 in (1.0, 4.2):                                                                              # cabinet rows, cross aisle at y 5 to 9
        r(x0, 1.5, x0 + 0.8, 5.0, CAB)
        r(x0, 9.0, x0 + 0.8, 12.5, CAB)
    r(18.6, 1.0, W_M - t, 5.0, STAIRS)                                                                 # staircase against the east wall
    return img


def obstacles_from_plan(img):
    """Axis-aligned boxes from the plan: per colour, runs of equal pixels per row, merged with identical runs in the next row."""
    a = np.asarray(img)
    h, w, _ = a.shape
    out = []
    for kind, colour in (("wall", WALL), ("cabinet", CAB), ("stairs", STAIRS)):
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
    obs = obstacles_from_plan(img)
    tx, ty = TABLE["centre_m"]
    obs.append({"name": "table", "pose": [round(ORIGIN[0] + tx, 3), round(ORIGIN[1] + ty, 3), 0.0], "size": [2 * TABLE["radius"]] * 2,
                "kind": "table", "shape": "cylinder"})
    shift = lambda p: [round(ORIGIN[0] + p[0], 3), round(ORIGIN[1] + p[1], 3)]      # noqa: E731
    return {"name": "showcase", "seed": 7, "obstacles": obs, "dock": shift(DOCK_M), "checkpoints": [shift(p) for p in CHECKPOINTS_M],
            "moving_obstacles": [], "corridor_width": 0.0, "clutter_density": 0.0, "moving": 0, "plan": img}


SPECTATOR = """    <model name="spectator">
      <static>true</static>
      <pose>0 -4 17 0 1.35 1.5708</pose>
      <link name="link">
        <sensor name="camera" type="camera">
          <always_on>true</always_on>
          <update_rate>15</update_rate>
          <topic>spectator/image</topic>
          <camera>
            <horizontal_fov>1.3</horizontal_fov>
            <image><width>1280</width><height>720</height><format>R8G8B8</format></image>
            <clip><near>0.5</near><far>60</far></clip>
          </camera>
        </sensor>
      </link>
    </model>
"""


FLOOR_RGB = (0.86, 0.84, 0.78)
COLOURS = {"wall": (0.45, 0.45, 0.5), "cabinet": (0.15, 0.35, 0.85), "stairs": (0.85, 0.2, 0.15), "table": (0.55, 0.35, 0.15)}


def _material(rgb):
    c = " ".join(str(v) for v in rgb)
    return f"<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse><specular>0 0 0 1</specular></material>"


def sdf(wd, camera=False):
    def model(o):
        h = {"wall": 2.0, "cabinet": 2.0, "stairs": 1.2, "table": TABLE["height"]}[o["kind"]]
        if o.get("shape") == "cylinder":
            geom = f'<cylinder><radius>{o["size"][0] / 2}</radius><length>{h}</length></cylinder>'
        else:
            geom = f'<box><size>{o["size"][0]} {o["size"][1]} {h}</size></box>'
        return (f'    <model name="{o["name"]}">\n      <static>true</static>\n      <pose>{o["pose"][0]} {o["pose"][1]} {h / 2} 0 0 0</pose>\n'
                f'      <link name="link">\n        <collision name="c"><geometry>{geom}</geometry></collision>\n'
                f'        <visual name="v"><geometry>{geom}</geometry>{_material(COLOURS[o["kind"]])}</visual>\n      </link>\n    </model>')
    base = g.sdf({**wd, "obstacles": []})
    # look only (physics and LiDAR do not care): light, ambient light, a pale floor and colours by kind; the first recording was almost black
    base = base.replace('<light type="directional" name="sun"><direction>-0.5 0.1 -0.9</direction></light>',
                        '<scene><ambient>0.65 0.65 0.65 1</ambient><background>0.75 0.82 0.9 1</background><shadows>false</shadows></scene>\n'
                        '    <light type="directional" name="sun"><cast_shadows>false</cast_shadows><diffuse>0.9 0.9 0.85 1</diffuse>'
                        '<specular>0.05 0.05 0.05 1</specular><direction>-0.3 0.2 -0.9</direction></light>')
    base = base.replace('<visual name="v"><geometry><plane><normal>0 0 1</normal><size>80 80</size></plane></geometry></visual>',
                        f'<visual name="v"><geometry><plane><normal>0 0 1</normal><size>80 80</size></plane></geometry>{_material(FLOOR_RGB)}</visual>')
    return base.replace("    <include>", "\n".join(model(o) for o in wd["obstacles"]) + "\n" + (SPECTATOR if camera else "") + "    <include>", 1)


def pgm(wd):
    origin, size = g.map_geometry(wd)
    occ = g._grid([o for o in wd["obstacles"] if o.get("shape") != "cylinder"], origin, size, g.MAP_RES)
    h = size[1]
    xs = origin[0] + (np.arange(size[0]) + 0.5) * g.MAP_RES
    ys = origin[1] + (h - 1 - np.arange(h) + 0.5) * g.MAP_RES
    for o in wd["obstacles"]:
        if o.get("shape") == "cylinder":
            occ |= (xs[None, :] - o["pose"][0]) ** 2 + (ys[:, None] - o["pose"][1]) ** 2 <= (o["size"][0] / 2) ** 2
    return f"P5\n{size[0]} {size[1]}\n255\n".encode() + np.where(occ, 0, 254).astype(np.uint8).tobytes()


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    print(write_world(ap.parse_args().out))
