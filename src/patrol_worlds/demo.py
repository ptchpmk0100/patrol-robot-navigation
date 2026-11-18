"""Demo video rendering (ticket F2d): draws what the robot senses and plans onto the camera frames of a showcase run.

Inputs of a run folder (written by make_demo_video.py / run_world_once.py --showcase --video):
  run_record.jsonl          ground-truth poses (the recorder listens to Gazebo only)
  overlay.jsonl             LiDAR scan and planned path of the Nav2 stack (overlay_logger.py; map frame = the robot's start frame)
  frames/ frames_chase/     PNG frames and frames.jsonl (simulation time of each frame) of the spectator and the chase camera
Output: composited frames (spectator view with the overlay and a status panel, chase view as a picture-in-picture).
Everything is aligned by simulation time; a scan or path older than max_age is not drawn rather than drawn in the wrong place.
"""
import bisect, json, math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import overlay, showcase

SCAN_MAX_AGE_S = 0.35
PLAN_MAX_AGE_S = 6.0
TRAIL_S = 45.0


def load_track(record_path, name="patrol_bot"):
    t, x, y, yaw = [], [], [], []
    for line in open(record_path):
        r = json.loads(line)
        if r.get("type") == "pose" and name in r["poses"]:
            p = r["poses"][name]
            t.append(r["t"]); x.append(p[0]); y.append(p[1]); yaw.append(overlay.robot_yaw(p[3:7]))
    order = np.argsort(t)
    t, x, y, yaw = (np.array(v, float)[order] for v in (t, x, y, yaw))
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    return {"t": t, "x": x, "y": y, "yaw": yaw, "dist": dist}


def nearest(ts, t):
    i = int(np.searchsorted(ts, t))
    if i <= 0:
        return 0
    if i >= len(ts):
        return len(ts) - 1
    return i if abs(ts[i] - t) < abs(t - ts[i - 1]) else i - 1


def nearest_within(ts, t, max_dt):
    """Index of the sample closest to t, or None if there is none within max_dt (a stream that ended earlier gives no frame, not a frozen one)."""
    if len(ts) == 0:
        return None
    i = nearest(ts, t)
    return i if abs(ts[i] - t) <= max_dt else None


def stream_shortfall(reference, other):
    """Seconds by which the last frame of `other` is earlier than the last frame of `reference` ((time, path) lists)."""
    return max(0.0, reference[-1][0] - other[-1][0]) if reference and other else float("inf")


def latest(items, t, max_age):
    """items: [(time, value)] sorted by time. The newest value not later than t, or None if there is none or it is older than max_age."""
    i = bisect.bisect_right([ts for ts, _ in items], t) - 1
    if i < 0 or t - items[i][0] > max_age:
        return None
    return items[i][1]


def load_overlay(path, start_xy):
    scans, plans = [], []
    if not Path(path).exists():
        return scans, plans
    for line in open(path):
        r = json.loads(line)
        if r["k"] == "scan":
            scans.append((r["t"], {"a0": r["a0"], "da": r["da"], "ranges": np.array(r["r"], float)}))
        elif r["k"] == "plan" and r["pts"]:
            plans.append((r["t"], np.array(r["pts"], float) + np.array(start_xy)))
    return sorted(scans, key=lambda s: s[0]), sorted(plans, key=lambda s: s[0])


def chase_pose(x, y, yaw):
    """World pose of the chase camera for a robot at (x, y, yaw): the sensor offset is given in the chassis frame."""
    ox, oy, oz, _, pitch, dyaw = showcase.CHASE["offset"]
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c * ox - s * oy, y + s * ox + c * oy, showcase.CHASSIS_Z + oz, 0.0, pitch, yaw + dyaw)


def load_frames(folder):
    folder = Path(folder)
    stamps = sorted((json.loads(l) for l in open(folder / "frames.jsonl")), key=lambda s: s["t"])      # the recorder writes with several threads
    return [(s["t"], folder / f"frame_{s['i']:06d}.png") for s in stamps]


def overlay_coverage(raw_path, drawn_path):
    """Fraction of pixels that the overlay changed."""
    a = np.asarray(Image.open(raw_path).convert("RGB")).astype(int)
    b = np.asarray(Image.open(drawn_path).convert("RGB")).astype(int)
    return float((np.abs(a - b).max(axis=2) > 12).mean())


def render(run_dir, spec, out_dir, final_note="", pip_width=448):
    """Writes out_dir/frame_%06d.png (new folder) and returns the number of frames and the list of (raw, drawn) paths of a few samples."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    track = load_track(run_dir / "run_record.jsonl")
    start = spec["start_pose"][:2]
    scans, plans = load_overlay(run_dir / "overlay.jsonl", start)
    main = load_frames(run_dir / "frames")
    chase = load_frames(run_dir / "frames_chase") if (run_dir / "frames_chase" / "frames.jsonl").exists() else []
    chase_t = np.array([t for t, _ in chase])
    cps = [{"id": c["id"], "position": c["position"], "radius": c["radius"]} for c in spec["checkpoints"]]
    dock = {"position": spec["dock"]["position"], "radius": spec["dock"]["radius"]}
    track_xy = [(float(t), float(x), float(y)) for t, x, y in zip(track["t"][::25], track["x"][::25], track["y"][::25])]      # about 10 Hz is plenty for the mission state
    moving = np.where(track["dist"] > 0.05)[0]
    t_move = float(track["t"][moving[0]]) if len(moving) else 0.0
    cam = overlay.Camera(showcase.SPECTATOR["pose"], showcase.SPECTATOR["hfov"], showcase.SPECTATOR["size"])
    inspect_s = spec["checkpoints"][0].get("inspect_s", 2.0) if spec["checkpoints"] else 2.0
    done_since = None
    samples = []
    for n, (t, path) in enumerate(main):
        i = nearest(track["t"], t)
        x, y, yaw = float(track["x"][i]), float(track["y"][i]), float(track["yaw"][i])
        st = overlay.checkpoint_states(track_xy, cps, dock, t, inspect_s=inspect_s)
        lo = int(np.searchsorted(track["t"], t - TRAIL_S))
        trail = np.column_stack([track["x"][lo:i + 1:6], track["y"][lo:i + 1:6]])
        scan, plan = latest(scans, t, SCAN_MAX_AGE_S), latest(plans, t, PLAN_MAX_AGE_S)
        if st["goal"] is None:
            plan = None
            done_since = t if done_since is None else done_since
        done_n = sum(c["state"] == "done" for c in st["checkpoints"])
        lines = [overlay.status_line(st), f"Checkpoints {done_n}/{len(cps)}   Mission {max(0.0, t - t_move):5.1f} s   Distance {track['dist'][i]:5.1f} m"]
        if done_since is not None and t - done_since > 1.0 and final_note:
            lines.append(final_note)
        scene = {"robot": (x, y, yaw), "scan": scan, "plan": plan, "trail": trail,
                 "checkpoints": st["checkpoints"], "dock": {**dock, "state": st["dock"]},
                 "halo": True, "hud": {"title": "Autonomous patrol (simulation)", "lines": lines, "anchor": "bottom-left",
                         "legend": [((80, 255, 120), "LiDAR scan"), (overlay.CYAN, "Planned path"), (overlay.BLUE, "Trail")]}}
        raw = Image.open(path).convert("RGBA")
        frame = overlay.draw_overlay(raw, cam, scene)
        ci = nearest_within(chase_t, t, max_dt=0.3) if chase else None
        if ci is not None:
            cpose = chase_pose(x, y, yaw)
            ccam = overlay.Camera(cpose, showcase.CHASE["hfov"], showcase.CHASE["size"])
            craw = Image.open(chase[ci][1]).convert("RGBA")
            cdrawn = overlay.draw_overlay(craw, ccam, {**scene, "hud": None, "halo": False})
            ph = round(pip_width * craw.height / craw.width)
            pip = cdrawn.resize((pip_width, ph), Image.LANCZOS)
            ox, oy = frame.width - pip_width - 16, frame.height - ph - 16
            d = ImageDraw.Draw(frame)
            d.rectangle([ox - 3, oy - 3, ox + pip_width + 2, oy + ph + 2], fill=(255, 255, 255, 255))
            frame.paste(pip, (ox, oy))
            d.rounded_rectangle([ox + 8, oy + 8, ox + 152, oy + 34], radius=6, fill=(15, 18, 24, 200))
            d.text((ox + 16, oy + 13), "Robot camera", font=overlay._font(overlay.FONT_BOLD, 16), fill=(255, 255, 255, 255))
        drawn = out_dir / f"frame_{n:06d}.png"
        frame.convert("RGB").save(drawn, compress_level=1)
        if n % max(1, len(main) // 8) == 0:
            samples.append((path, drawn))
    return len(main), samples
