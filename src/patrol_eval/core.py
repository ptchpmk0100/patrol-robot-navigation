"""Evaluator core. Inputs: mission spec (dict) and run record (JSON lines). Output: one verdict dict.

Definitions (also the contract the later tickets rely on):
- failed start: no pose rows for the robot, or it never moved 0.1 m from its first pose.
- truncated: the record has no harness section, or a line that is not valid JSON.
- visit: the robot centre stays inside the checkpoint radius for at least `inspect_s` of sim time without leaving;
  the visit completes when that time is reached. visited_order lists checkpoint ids by completion time.
- dock reached: the first row inside the dock radius at or after the completion of the last visited checkpoint.
- collision: a contact event between the robot and an entity that is neither "ground" nor the robot itself;
  events separated by less than 0.2 s with the same partner are one collision.
- mission_time_moving: dock time minus the time of the first row 0.05 m away from the first pose. It leaves out start-up and
  any idle hold before the robot moves, and needs nothing from the stack (mission_time counts from the first pose row).
- clearance: smallest gap between the robot footprint rectangle and any static obstacle rectangle over the run.
"""
import json, math

from . import metrics
from .idleness import idleness as _idleness

SCHEMA = 1
COLLISION_GAP_S = 0.2
MOVED_M = 0.1
MOTION_START_M = 0.05    # first row this far from the first pose = the robot has started to move
WORLDS = {}     # world name -> function(spec) -> list of obstacles; the world generator registers itself here


def register_world(name, fn):
    WORLDS[name] = fn


def _obstacles(spec):
    fn = WORLDS.get(spec.get("world"))
    return fn(spec) if fn else spec.get("obstacles", [])


def _read(path):
    header, rows, contacts, harness, truncated = None, [], [], None, False
    with open(path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                truncated = True
                continue
            kind = rec.get("type")
            if kind == "header":
                header = rec
            elif kind == "pose":
                rows.append(rec)
            elif kind == "contact":
                contacts.append(rec)
            elif kind == "harness":
                harness = rec
    if harness is None:
        truncated = True
    return header, rows, contacts, harness, truncated


def _yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _rect(cx, cy, yaw, hl, hw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(cx + c * dx - s * dy, cy + s * dx + c * dy) for dx, dy in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def _overlap(a, b):
    for poly in (a, b):
        for i in range(4):
            x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % 4]
            nx, ny = y2 - y1, x1 - x2
            pa = [nx * x + ny * y for x, y in a]; pb = [nx * x + ny * y for x, y in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def _point_seg(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    u = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + u * dx), py - (ay + u * dy))


def _gap(a, b):
    if _overlap(a, b):
        return 0.0
    best = math.inf
    for p, poly in ((a, b), (b, a)):
        for pt in p:
            for i in range(4):
                best = min(best, _point_seg(pt, poly[i], poly[(i + 1) % 4]))
    return best


def _unreachable_after_events(spec, bot, done_at):
    """Checkpoints (and the dock) that a "block" event of the spec made unreachable: no collision-free path on the grid from where the
    robot was when the block appeared. Only checkpoints not visited before the event are considered."""
    unreachable, dock_gone = set(), False
    for ev in spec.get("events", []):
        if ev["type"] != "block" or not bot:
            continue
        here = next((b[1:3] for b in bot if b[0] >= ev["t"]), bot[-1][1:3])
        blocked_spec = {**spec, "obstacles": list(_obstacles(spec)) + [{"name": "blocker", "pose": ev["pose"], "size": ev["size"]}]}
        grid, (x0, y0) = metrics._grid(blocked_spec)
        cell = lambda p: (int((p[0] - x0) / metrics.GRID_RES), int((p[1] - y0) / metrics.GRID_RES))     # noqa: E731
        for cp in spec["checkpoints"]:
            if (cp["id"] not in done_at or done_at[cp["id"]] > ev["t"]) and metrics._astar(grid, cell(here), cell(cp["position"])) is None:
                unreachable.add(cp["id"])
        if metrics._astar(grid, cell(here), cell(spec["dock"]["position"])) is None:
            dock_gone = True
    return unreachable, dock_gone


def evaluate(spec, record_path):
    name = spec["robot"]["name"]
    hl, hw = spec["robot"]["half_length"], spec["robot"]["half_width"]
    header, rows, contacts, harness, truncated = _read(record_path)
    bot = [(r["t"], r["poses"][name][0], r["poses"][name][1], _yaw(r["poses"][name][3:7])) for r in rows if name in r["poses"]]
    bot.sort(key=lambda r: r[0])
    reasons = []

    failed_start = (not bot) or max(math.dist(bot[0][1:3], b[1:3]) for b in bot) < MOVED_M
    aborted = bool(harness and harness.get("aborted"))
    if truncated: reasons.append("record_truncated")
    if aborted: reasons.append("aborted")
    if failed_start: reasons.append("failed_start")

    # visits
    cps, done_at = [], {}
    for cp in spec["checkpoints"]:
        cx, cy = cp["position"]; entered = None; done = None
        for t, x, y, _ in bot:
            inside = math.hypot(x - cx, y - cy) <= cp["radius"]
            if inside and entered is None:
                entered = t
            elif not inside:
                entered = None
            if inside and done is None and t - entered >= cp["inspect_s"]:
                done = t
        cps.append({"id": cp["id"], "visited": done is not None, "t_done": done})
        if done is not None:
            done_at[cp["id"]] = done
    visited_order = sorted(done_at, key=done_at.get)
    spec_order = [c["id"] for c in spec["checkpoints"] if c["id"] in done_at]
    in_order = visited_order == spec_order
    unreachable, dock_unreachable = _unreachable_after_events(spec, bot, done_at)
    skipped = [{"id": c["id"], "reason": "unreachable" if c["id"] in unreachable else "not_visited"}
               for c in spec["checkpoints"] if c["id"] not in done_at]
    if any(not c.get("optional") and c["id"] not in done_at and c["id"] not in unreachable for c in spec["checkpoints"]):
        reasons.append("checkpoint_not_visited")
    if not in_order:
        reasons.append("out_of_order")

    # dock
    t_last = max(done_at.values()) if done_at else (bot[0][0] if bot else 0.0)
    dock_time = None
    dx, dy = spec["dock"]["position"]
    for t, x, y, _ in bot:
        if t >= t_last and math.hypot(x - dx, y - dy) <= spec["dock"]["radius"]:
            dock_time = t
            break
    t0 = bot[0][0] if bot else 0.0
    mission_time = None if dock_time is None else dock_time - t0
    t_move = next((b[0] for b in bot if math.dist(bot[0][1:3], b[1:3]) >= MOTION_START_M), None)
    mission_time_moving = None if dock_time is None or t_move is None else dock_time - t_move
    if dock_time is None:
        if not failed_start and not dock_unreachable:
            reasons.append("dock_not_reached")
    if (mission_time is not None and mission_time > spec["time_limit_s"]) or \
       (dock_time is None and bot and bot[-1][0] - t0 >= spec["time_limit_s"]):
        reasons.append("time_limit")

    # collisions
    ignore = set(spec.get("ignore_contacts", ["ground"])) | {name}
    last, episodes, partners = {}, 0, set()
    for c in sorted(contacts, key=lambda c: c["t"]):
        ents = c.get("entities", [])
        if name not in ents:
            continue
        for other in (e for e in ents if e not in ignore):
            if other not in last or c["t"] - last[other] > COLLISION_GAP_S:
                episodes += 1
            last[other] = c["t"]
            partners.add(other)
    if episodes:
        reasons.append("collision")

    # clearance and path length
    obstacles = [(o, _rect(o["pose"][0], o["pose"][1], o["pose"][2], o["size"][0] / 2, o["size"][1] / 2),
                  math.hypot(o["size"][0] / 2, o["size"][1] / 2)) for o in _obstacles(spec)]
    robot_r = math.hypot(hl, hw)
    best = math.inf if obstacles else None
    if obstacles:
        for t, x, y, yaw in bot:
            fp = None
            for o, poly, r in obstacles:
                if math.hypot(x - o["pose"][0], y - o["pose"][1]) - robot_r - r >= best:
                    continue
                fp = fp or _rect(x, y, yaw, hl, hw)
                best = min(best, _gap(fp, poly))
    path_length = sum(math.dist(a[1:3], b[1:3]) for a, b in zip(bot, bot[1:]))

    return {"schema": SCHEMA, "pass": not reasons, "reasons": reasons, "failed_start": failed_start,
            "truncated": truncated, "aborted": aborted, "checkpoints": cps, "visited_order": visited_order,
            "in_order": in_order, "skipped": skipped, "unreachable": sorted(unreachable), "dock_unreachable": dock_unreachable, "dock_reached": dock_time is not None, "dock_time": dock_time,
            "mission_time": mission_time, "mission_time_moving": mission_time_moving, "time_limit_s": spec["time_limit_s"], "collisions": episodes,
            "collided_with": sorted(partners), "min_clearance": best, "path_length": path_length,
            "record_rows": len(bot),
            "idleness": _idleness([c["id"] for c in spec["checkpoints"]], done_at, t0, bot[-1][0] if bot else t0)}
