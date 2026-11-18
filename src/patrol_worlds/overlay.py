"""Overlay drawing for the demo video (ticket F2d): what the robot senses and plans, drawn onto the frames of the Gazebo cameras.

The cameras are fixed (the spectator) or rigid on the robot (the chase camera), so a world point maps to a pixel by a pinhole model.
Data comes from logs written next to the run record: the LiDAR scan and the planned path (overlay_logger.py), the ground-truth pose
(run_record.jsonl). Nothing here is part of the stack under test.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont


class Camera:
    """Gazebo camera: x forward, y left, z up; positive pitch looks down; pose = x y z roll pitch yaw (roll is not used)."""

    def __init__(self, pose, hfov, size):
        self.pos = np.array(pose[:3], float)
        pitch, yaw = pose[4], pose[5]
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        self.r = rz @ ry                                  # camera to world
        self.w, self.h = size
        self.f = (self.w / 2) / math.tan(hfov / 2)

    def project(self, pts):
        """(N, 3) world points -> (N, 3) of (u, v, depth); u and v are NaN for points behind the camera."""
        pc = (np.asarray(pts, float) - self.pos) @ self.r
        depth = pc[:, 0]
        ok = depth > 1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.where(ok, self.w / 2 - self.f * pc[:, 1] / depth, np.nan)
            v = np.where(ok, self.h / 2 - self.f * pc[:, 2] / depth, np.nan)
        return np.stack([u, v, depth], axis=1)


# ------------------------------------------------------------------ what the robot is doing, from the ground-truth track

def robot_yaw(q):
    """Yaw of a quaternion given as (x, y, z, w)."""
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def checkpoint_states(track, checkpoints, dock, t, inspect_s=2.0):
    """The mission as seen from the ground-truth track [(t, x, y)] up to time t. A checkpoint counts when the robot first comes within its
    radius while all earlier ones are done, and is done inspect_s seconds later; the dock counts after the last checkpoint."""
    n = len(checkpoints)
    entered = [None] * n
    k = 0                                                       # index of the checkpoint being approached or inspected
    dock_done = False
    for ts, x, y in track:
        if ts > t:
            break
        if k < n and entered[k] is None and math.dist((x, y), checkpoints[k]["position"]) <= checkpoints[k]["radius"]:
            entered[k] = ts
        if k < n and entered[k] is not None and ts - entered[k] >= inspect_s:
            k += 1
        if k == n and not dock_done and math.dist((x, y), dock["position"]) <= dock["radius"]:
            dock_done = True
    states = [{**c, "state": "done" if i < k else ("current" if i == k else "pending")} for i, c in enumerate(checkpoints)]
    inspecting = k < n and entered[k] is not None
    goal = None if dock_done else (checkpoints[k]["id"] if k < n else "dock")
    return {"checkpoints": states, "dock": "done" if dock_done else ("current" if k == n else "pending"), "goal": goal, "inspecting": inspecting}


def status_line(st):
    goal = st["goal"]
    if goal is None:
        return "Patrol complete"
    if goal == "dock":
        return "Returning to the dock"
    num = goal.replace("cp", "")
    return f"Inspecting checkpoint {num}" if st["inspecting"] else f"Driving to checkpoint {num}"


# ------------------------------------------------------------------ drawing

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
GREEN, AMBER, WHITE, CYAN, BLUE = (60, 220, 100), (255, 190, 0), (255, 255, 255), (0, 220, 255), (140, 170, 255)


def _font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def _ring(cx, cy, r, z=0.03, n=48):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a), np.full(n, z)], axis=1)


def _poly(draw, cam, pts3, fill, width, closed=False):
    uvd = cam.project(pts3)
    ok = ~np.isnan(uvd[:, 0])
    seq = [(float(u), float(v)) for (u, v, _), o in zip(uvd, ok) if o]
    if len(seq) >= 2:
        draw.line(seq + ([seq[0]] if closed and len(seq) == len(uvd) else []), fill=fill, width=width, joint="curve")
    return seq


def _label(draw, cam, xyz, text, colour, size=22):
    uvd = cam.project(np.array([xyz]))[0]
    if np.isnan(uvd[0]):
        return
    f = _font(FONT_BOLD, size)
    box = draw.textbbox((0, 0), text, font=f)
    w, h = box[2] - box[0], box[3] - box[1]
    x, y = uvd[0] - w / 2, uvd[1] - h / 2
    draw.rounded_rectangle([x - 6, y - 4, x + w + 6, y + h + 6], radius=6, fill=(15, 18, 24, 215), outline=colour + (255,), width=2)
    draw.text((x, y), text, font=f, fill=colour + (255,))


def draw_overlay(img, cam, scene):
    """img: RGBA frame; scene: {"robot": (x, y, yaw), "scan": {"a0", "da", "ranges"} | None, "plan": (N, 2) | None, "trail": (N, 2) | None,
    "checkpoints": [{"id", "position", "radius", "state"}], "dock": {...} | None, "hud": {"title", "lines", "legend"} | None}."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    stops = list(scene.get("checkpoints") or []) + ([{**scene["dock"], "id": "dock"}] if scene.get("dock") else [])
    for c in stops:
        state = c.get("state", "pending")
        col = GREEN if state == "done" else AMBER if state == "current" else WHITE
        ring = _ring(c["position"][0], c["position"][1], c["radius"])
        uvd = cam.project(ring)
        if state == "current" and not np.isnan(uvd[:, 0]).any():
            d.polygon([(float(u), float(v)) for u, v, _ in uvd], fill=AMBER + (60,))
        _poly(d, cam, ring, col + (255 if state != "pending" else 210,), 5 if state == "current" else 3, closed=True)
    if scene.get("trail") is not None and len(scene["trail"]) > 1:
        _poly(d, cam, np.column_stack([scene["trail"], np.full(len(scene["trail"]), 0.04)]), BLUE + (170,), 3)
    if scene.get("plan") is not None and len(scene["plan"]) > 1:
        plan = np.asarray(scene["plan"], float)
        seq = _poly(d, cam, np.column_stack([plan, np.full(len(plan), 0.06)]), CYAN + (235,), 4)
        if len(seq) >= 2:                                                # arrow head at the goal end
            (x0, y0), (x1, y1) = seq[-2], seq[-1]
            ang = math.atan2(y1 - y0, x1 - x0)
            d.polygon([(x1, y1), (x1 - 16 * math.cos(ang - 0.45), y1 - 16 * math.sin(ang - 0.45)),
                       (x1 - 16 * math.cos(ang + 0.45), y1 - 16 * math.sin(ang + 0.45))], fill=CYAN + (255,))
    if scene.get("halo"):                                                # a ring around the robot so it is easy to find in a wide shot
        x, y, _ = scene["robot"]
        _poly(d, cam, _ring(x, y, 0.95, z=0.05), (255, 90, 200, 255), 4, closed=True)
    scan = scene.get("scan")
    if scan is not None:
        x, y, yaw = scene["robot"]
        rng = np.asarray(scan["ranges"], float)
        idx = np.arange(0, len(rng), 2)
        idx = idx[(rng[idx] > 0.25)]
        ang = scan["a0"] + idx * scan["da"] + yaw
        ends = np.stack([x + rng[idx] * np.cos(ang), y + rng[idx] * np.sin(ang), np.full(len(idx), 0.35)], axis=1)
        o = cam.project(np.array([[x, y, 0.35]]))[0]
        e = cam.project(ends)
        for (u, v, _) in e:
            if not (np.isnan(u) or np.isnan(o[0])):
                d.line([(float(o[0]), float(o[1])), (float(u), float(v))], fill=(80, 255, 120, 75), width=1)
        for (u, v, _) in e:
            if not np.isnan(u):
                d.ellipse([u - 2, v - 2, u + 2, v + 2], fill=(190, 255, 60, 235))
    for c in stops:
        state = c.get("state", "pending")
        name = "DOCK" if c["id"] == "dock" else "CP" + c["id"].replace("cp", "")
        _label(d, cam, (c["position"][0], c["position"][1], 1.6), name + (" ✓" if state == "done" else ""),
               GREEN if state == "done" else AMBER if state == "current" else WHITE, size=22 if state == "current" else 18)
    hud = scene.get("hud")
    if hud:
        ft, fl = _font(FONT_BOLD, 26), _font(FONT, 20)
        lines = hud.get("lines", [])
        legend = hud.get("legend", [])
        w = max([d.textlength(hud["title"], font=ft)] + [d.textlength(s, font=fl) for s in lines] + [d.textlength(s, font=fl) + 44 for _, s in legend]) + 36
        h = 16 + 34 + 28 * len(lines) + (10 + 26 * len(legend) if legend else 0) + 14
        top = img.height - h - 16 if hud.get("anchor") == "bottom-left" else 16
        d.rounded_rectangle([16, top, 16 + w, top + h], radius=12, fill=(15, 18, 24, 195))
        y = top + 10
        d.text((34, y), hud["title"], font=ft, fill=(255, 255, 255, 255))
        y += 40
        for s in lines:
            d.text((34, y), s, font=fl, fill=(230, 232, 236, 255))
            y += 28
        y += 8
        for col, s in legend:
            d.line([(34, y + 13), (66, y + 13)], fill=tuple(col) + (255,), width=4)
            d.text((76, y), s, font=fl, fill=(230, 232, 236, 255))
            y += 26
    return Image.alpha_composite(img.convert("RGBA"), layer)
