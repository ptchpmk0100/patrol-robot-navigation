"""Seeded indoor world generator v1 (ticket 18): rooms, a central corridor, doorways, racks, pillars and clutter.

A world is a dict (see `generate`). One obstacle list produces the Gazebo world (SDF), the saved occupancy map (PGM + YAML)
and the mission spec, exactly as for the hand-written world, so the three cannot disagree. All obstacles are axis-aligned
boxes (yaw 0), 2 m tall and static. The same seed and difficulty give byte-identical files.

Layout: one horizontal corridor of width `corridor_width` along y = 0; a row of 3 or 4 rooms above it and one below it.
Every room has a doorway (width 1.3 to 1.7 m) to the corridor; walls between neighbouring rooms have a doorway with
probability 0.5. Racks, pillars and clutter are placed with at least `MIN_GAP` between any two things, and none within
`APRON` of a doorway. The dock (and robot start) is at the west end of the corridor.

Difficulty parameters: corridor_width (m, 1.5 to 3.0), clutter_density (0 to 1: how many racks, pillars and boxes),
moving (number of moving obstacles; only listed in the spec for now, the scenarios of ticket 23 animate them).

Run:  python -m patrol_worlds.generated --seeds 0-9 --out DIR   (writes DIR/gen_s<seed>/{world.sdf,map.pgm,map.yaml,mission.json})
"""
import argparse, json, math, random
from collections import deque
from pathlib import Path

import numpy as np

WALL_T = 0.2
WALL_H = 2.0
MIN_GAP = 1.1            # free gap between furniture, and between furniture and a wall (robot is 1.0 x 0.6 m)
APRON = 1.5              # no furniture within this distance of a doorway centre
ROBOT = {"name": "patrol_bot", "half_length": 0.5, "half_width": 0.39}      # 1.0 m body, 0.6 m wide, wheels stick out to y = +-0.39
MAP_RES = 0.05
INFLATE = 0.45           # connectivity radius: between the half width (0.3 m) and the circumscribed radius (0.58 m) of the footprint
MAX_ATTEMPTS = 30
DEFAULTS = {"corridor_width": 2.0, "clutter_density": 0.5, "moving": 0, "n_checkpoints": 3}


def _box(name, cx, cy, sx, sy, kind):
    return {"name": name, "pose": [round(cx, 3), round(cy, 3), 0.0], "size": [round(sx, 3), round(sy, 3)], "kind": kind}


def _segments(lo, hi, gaps):
    """Pieces of the interval [lo, hi] left after removing the gaps (each gap is (centre, width))."""
    out, cur = [], lo
    for c, w in sorted(gaps):
        if c - w / 2 > cur + 1e-6:
            out.append((cur, c - w / 2))
        cur = c + w / 2
    if hi > cur + 1e-6:
        out.append((cur, hi))
    return out


def _aabb(o):
    return (o["pose"][0] - o["size"][0] / 2, o["pose"][1] - o["size"][1] / 2,
            o["pose"][0] + o["size"][0] / 2, o["pose"][1] + o["size"][1] / 2)


def _aabb_gap(a, b):
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def _grid(obstacles, origin, size, res):
    """Boolean occupancy grid, row 0 = largest y; a cell is occupied if its centre lies inside a box."""
    w, h = size
    xs = origin[0] + (np.arange(w) + 0.5) * res
    ys = origin[1] + (h - 1 - np.arange(h) + 0.5) * res
    occ = np.zeros((h, w), dtype=bool)
    for o in obstacles:
        occ |= (np.abs(xs - o["pose"][0]) <= o["size"][0] / 2)[None, :] & (np.abs(ys - o["pose"][1]) <= o["size"][1] / 2)[:, None]
    return occ


def inflate(occ, res, radius):
    """Grow every occupied cell by `radius` metres (a disc of whole cells)."""
    h, w = occ.shape
    r = math.ceil(radius / res)
    blocked = occ.copy()
    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            if di * di + dj * dj <= r * r and (di or dj):
                sj0, sj1 = max(0, dj), h + min(0, dj)
                si0, si1 = max(0, di), w + min(0, di)
                blocked[sj0:sj1, si0:si1] |= occ[sj0 - dj:sj1 - dj, si0 - di:si1 - di]
    return blocked


def connected(occ, origin, res, points, inflate_m=INFLATE):
    """For each point: is it reachable from the first point on the grid once obstacles are grown by `inflate_m` metres?"""
    h, w = occ.shape
    blocked = inflate(occ, res, inflate_m)
    cell = lambda p: (int((p[0] - origin[0]) / res), h - 1 - int((p[1] - origin[1]) / res))     # noqa: E731
    start = cell(points[0])
    seen = np.zeros_like(occ)
    ok = [False] * len(points)
    if blocked[start[1], start[0]]:
        return ok
    seen[start[1], start[0]] = True
    q = deque([start])
    while q:
        i, j = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < w and 0 <= nj < h and not seen[nj, ni] and not blocked[nj, ni]:
                seen[nj, ni] = True
                q.append((ni, nj))
    for k, p in enumerate(points):
        i, j = cell(p)
        ok[k] = 0 <= i < w and 0 <= j < h and bool(seen[j, i])
    return ok


def map_geometry(world):
    xs = [v for o in world["obstacles"] for v in (_aabb(o)[0], _aabb(o)[2])]
    ys = [v for o in world["obstacles"] for v in (_aabb(o)[1], _aabb(o)[3])]
    ox = math.floor((min(xs) - 1.0) / MAP_RES) * MAP_RES
    oy = math.floor((min(ys) - 1.0) / MAP_RES) * MAP_RES
    w = math.ceil((max(xs) + 1.0 - ox) / MAP_RES)
    h = math.ceil((max(ys) + 1.0 - oy) / MAP_RES)
    return (round(ox, 3), round(oy, 3)), (w, h)


def _try(seed, attempt, corridor_width, clutter_density, moving, n_checkpoints):
    rng = random.Random(f"patrol-world/{seed}/{attempt}")
    cw, T = corridor_width, WALL_T
    n_cols = rng.choice([3, 4])
    widths = [round(rng.uniform(5.5, 7.0), 1) for _ in range(n_cols)]
    rh = {"t": round(rng.uniform(5.0, 6.5), 1), "b": round(rng.uniform(5.0, 6.5), 1)}
    inner_w = sum(widths) + (n_cols - 1) * T
    xmin = -inner_w / 2
    xl, x = [], xmin
    for w in widths:
        xl.append(x)
        x += w + T
    xr = [a + w for a, w in zip(xl, widths)]
    xmax = xr[-1]
    ytop, ybot = cw / 2 + T + rh["t"], -(cw / 2 + T + rh["b"])
    obstacles, doors, rooms = [], [], []

    # outer walls
    obstacles += [_box("wall_n", 0, ytop + T / 2, inner_w + 2 * T, T, "wall"), _box("wall_s", 0, ybot - T / 2, inner_w + 2 * T, T, "wall"),
                  _box("wall_w", xmin - T / 2, (ytop + ybot) / 2, T, ytop - ybot, "wall"),
                  _box("wall_e", xmax + T / 2, (ytop + ybot) / 2, T, ytop - ybot, "wall")]
    # corridor walls with one doorway per room, partitions between rooms
    for side, sign in (("t", 1), ("b", -1)):
        y_wall = sign * (cw / 2 + T / 2)
        gaps = []
        for k in range(n_cols):
            dw = round(rng.uniform(1.3, 1.7), 1)
            c = round(rng.uniform(xl[k] + 0.9 + dw / 2, xr[k] - 0.9 - dw / 2), 2)
            gaps.append((c, dw))
            doors.append({"center": [c, y_wall], "width": dw, "room": f"{side}{k}"})
        for i, (a, b) in enumerate(_segments(xmin, xmax, gaps)):
            obstacles.append(_box(f"cwall_{side}{i}", (a + b) / 2, y_wall, b - a, T, "wall"))
        y_lo, y_hi = (cw / 2 + T, ytop) if sign > 0 else (ybot, -(cw / 2 + T))
        for k in range(n_cols - 1):
            xp = xr[k] + T / 2
            pg = []
            if rng.random() < 0.5:
                dw = round(rng.uniform(1.3, 1.7), 1)
                c = round(rng.uniform(y_lo + 0.9 + dw / 2, y_hi - 0.9 - dw / 2), 2)
                pg.append((c, dw))
                doors.append({"center": [xp, c], "width": dw, "room": f"{side}{k}"})
                doors.append({"center": [xp, c], "width": dw, "room": f"{side}{k + 1}"})
            for i, (a, b) in enumerate(_segments(y_lo, y_hi, pg)):
                obstacles.append(_box(f"part_{side}{k}_{i}", xp, (a + b) / 2, T, b - a, "wall"))
        for k in range(n_cols):
            rooms.append({"id": f"{side}{k}", "x": [xl[k], xr[k]], "y": [y_lo, y_hi]})

    # furniture
    walls = [_aabb(o) for o in obstacles]
    furniture = []
    for room in rooms:
        rdoors = [d["center"] for d in doors if d["room"] == room["id"]]
        n_racks = int(round(clutter_density * rng.uniform(0.5, 2.5)))
        n_pillars = int(round(clutter_density * rng.uniform(0.0, 2.0)))
        n_boxes = int(round(clutter_density * rng.uniform(2.0, 6.0)))
        wanted = [("rack", rng.choice([(2.0, 0.5), (2.6, 0.5), (3.0, 0.6)]), rng.random() < 0.5) for _ in range(n_racks)]
        wanted += [("pillar", (0.4, 0.4), False) for _ in range(n_pillars)]
        wanted += [("box", (round(rng.uniform(0.3, 0.6), 2), round(rng.uniform(0.3, 0.6), 2)), False) for _ in range(n_boxes)]
        count = 0
        for kind, (sx, sy), vertical in wanted:
            if vertical:
                sx, sy = sy, sx
            for _ in range(60):
                cx = rng.uniform(room["x"][0] + MIN_GAP + sx / 2, room["x"][1] - MIN_GAP - sx / 2)
                cy = rng.uniform(room["y"][0] + MIN_GAP + sy / 2, room["y"][1] - MIN_GAP - sy / 2)
                o = _box(f"{kind}_{room['id']}_{count}", cx, cy, sx, sy, kind)
                if any(math.dist(o["pose"][:2], d) < APRON + max(sx, sy) / 2 for d in rdoors):
                    continue
                if all(_aabb_gap(_aabb(o), _aabb(f)) >= MIN_GAP for f in furniture):
                    furniture.append(o)
                    count += 1
                    break
    obstacles += furniture

    # dock, checkpoints
    dock = [round(xmin + 1.0, 3), 0.0]
    world = {"seed": seed, "attempt": attempt, "corridor_width": cw, "clutter_density": clutter_density, "rooms": rooms,
             "doors": doors, "obstacles": obstacles, "dock": dock}
    origin, size = map_geometry(world)
    occ = _grid(obstacles, origin, size, MAP_RES)
    chosen = rng.sample(rooms, n_checkpoints)
    cps = []
    for room in chosen:
        for _ in range(300):
            p = [round(rng.uniform(room["x"][0] + 1.2, room["x"][1] - 1.2), 2), round(rng.uniform(room["y"][0] + 1.2, room["y"][1] - 1.2), 2)]
            probe = _box("p", p[0], p[1], 0.0, 0.0, "probe")
            near_door = any(math.dist(p, d["center"]) < 1.2 for d in doors)
            if not near_door and all(_aabb_gap(_aabb(probe), _aabb(f)) >= MIN_GAP for f in furniture):
                cps.append(p)
                break
        else:
            return None
    order, cur, left = [], dock, list(cps)
    while left:                                     # nearest-neighbour visiting order from the dock
        nxt = min(left, key=lambda q: math.dist(cur, q))
        order.append(nxt); left.remove(nxt); cur = nxt
    pts = [dock] + order
    if not all(connected(occ, origin, MAP_RES, pts)):
        return None
    movers = []
    half = round(cw / 2 - 0.3, 3)                      # a mover (0.5 m wide) walks across the hall, wall to wall, and back
    for i in range(moving):
        a = round(rng.uniform(xmin + 3.0, xmax - 5.0), 2)
        movers.append({"name": f"mover{i}", "kind": rng.choice(["person", "cart"]), "size": [0.5, 0.5],
                       "route": [[a, -half], [a, half]], "speed": 0.4})
    world.update(checkpoints=order, moving_obstacles=movers)
    return world


def generate(seed, corridor_width=DEFAULTS["corridor_width"], clutter_density=DEFAULTS["clutter_density"],
             moving=DEFAULTS["moving"], n_checkpoints=DEFAULTS["n_checkpoints"]):
    """Return the world dict for a seed. Retries with the next attempt number until start, checkpoints and dock are connected."""
    if not 1.5 <= corridor_width <= 3.0:
        raise ValueError("corridor_width must be between 1.5 and 3.0 m")
    if not 0.0 <= clutter_density <= 1.0:
        raise ValueError("clutter_density must be between 0 and 1")
    for attempt in range(MAX_ATTEMPTS):
        w = _try(seed, attempt, corridor_width, clutter_density, moving, n_checkpoints)
        if w is not None:
            w["name"] = f"gen_s{seed}"
            w["moving"] = moving
            return w
    raise RuntimeError(f"no connected world for seed {seed} after {MAX_ATTEMPTS} attempts")


def spec(world):
    start = [world["dock"][0], world["dock"][1], 0.0]
    return {"schema": 1, "world": world["name"], "seed": world["seed"], "start_pose": start, "robot": ROBOT,
            "checkpoints": [{"id": f"cp{i + 1}", "position": p, "radius": 0.5, "inspect_s": 2.0, "optional": False}
                            for i, p in enumerate(world["checkpoints"])],
            "dock": {"position": world["dock"], "radius": 0.5},
            "obstacles": [{k: o[k] for k in ("name", "pose", "size")} for o in world["obstacles"]],
            "moving_obstacles": world["moving_obstacles"], "difficulty": {"corridor_width": world["corridor_width"],
                                                                         "clutter_density": world["clutter_density"],
                                                                         "moving": world["moving"]},
            "fault_script": None, "stack": "nav2_baseline", "time_limit_s": 600.0}


def sdf(world):
    models = "\n".join(
        f'    <model name="{o["name"]}">\n      <static>true</static>\n      <pose>{o["pose"][0]} {o["pose"][1]} {WALL_H / 2} 0 0 0</pose>\n'
        f'      <link name="link">\n'
        f'        <collision name="c"><geometry><box><size>{o["size"][0]} {o["size"][1]} {WALL_H}</size></box></geometry></collision>\n'
        f'        <visual name="v"><geometry><box><size>{o["size"][0]} {o["size"][1]} {WALL_H}</size></box></geometry></visual>\n'
        f'      </link>\n    </model>' for o in world["obstacles"])
    sx, sy = world["dock"]
    return f"""<?xml version="1.0"?>
<!-- generated by patrol_worlds.generated (seed {world['seed']}); do not edit by hand -->
<sdf version="1.9">
  <world name="{world['name']}">
    <physics name="4ms" type="dart">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster">
      <dynamic_pose_hz>250</dynamic_pose_hz>
    </plugin>
    <light type="directional" name="sun"><direction>-0.5 0.1 -0.9</direction></light>
    <model name="ground">
      <static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>80 80</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>80 80</size></plane></geometry></visual>
      </link>
    </model>
{models}
    <include><uri>model://patrol_bot</uri><pose>{sx} {sy} 0.16 0 0 0</pose></include>
  </world>
</sdf>
"""


def pgm(world):
    origin, size = map_geometry(world)
    occ = _grid(world["obstacles"], origin, size, MAP_RES)
    return f"P5\n{size[0]} {size[1]}\n255\n".encode() + np.where(occ, 0, 254).astype(np.uint8).tobytes()


def map_yaml(world):
    origin, _ = map_geometry(world)
    return (f"image: map.pgm\nmode: trinary\nresolution: {MAP_RES}\norigin: [{origin[0]}, {origin[1]}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")


def write_world(world, out):
    """Write world.sdf, map.pgm, map.yaml and mission.json into out/<world name>/ and return that folder."""
    d = Path(out) / world["name"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "world.sdf").write_text(sdf(world))
    (d / "map.pgm").write_bytes(pgm(world))
    (d / "map.yaml").write_text(map_yaml(world))
    (d / "mission.json").write_text(json.dumps(spec(world), indent=1, sort_keys=True) + "\n")
    return d


def _seeds(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True, help="e.g. 0-9 or 3,7,12")
    ap.add_argument("--out", required=True)
    ap.add_argument("--corridor-width", type=float, default=DEFAULTS["corridor_width"])
    ap.add_argument("--clutter", type=float, default=DEFAULTS["clutter_density"])
    ap.add_argument("--moving", type=int, default=DEFAULTS["moving"])
    a = ap.parse_args()
    for s in _seeds(a.seeds):
        print(write_world(generate(s, a.corridor_width, a.clutter, a.moving), a.out))
