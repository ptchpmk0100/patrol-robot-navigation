"""Render the warehouse courier preview from a physical MuJoCo replay."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mobile_fusion.mission import COMMAND_DT, DEPOT_POSE, explore_trace
from mobile_fusion.warehouse import DEFAULT_DELIVERY_GOAL, WarehouseWorld


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs" / "courier_preview.mp4"
PHASE_LABELS = {
    "EXPLORE": "Explore unknown aisles",
    "RETURN_EXPLORE": "Return with saved map",
    "DELIVER": "Deliver selected goal",
    "RETURN_DELIVERY": "Return to depot",
}


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _map_panel(trace: dict, step: int, goal: np.ndarray) -> Image.Image:
    index = min(step // 10, len(trace["map_frames"]) - 1)
    grid = trace["map_frames"][index]
    route = trace["route_frames"][index]
    rgb = np.empty((*grid.shape, 3), dtype=np.uint8)
    rgb[:] = (38, 49, 63)
    rgb[grid == 0] = (192, 205, 211)
    rgb[grid == 1] = (225, 84, 74)
    rgb[route == 1] = (54, 130, 245)
    panel = Image.fromarray(np.flipud(rgb)).resize((420, 420), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(panel)
    origin = trace["map_origin"]
    resolution = float(trace["map_resolution"])

    def screen(point: np.ndarray) -> tuple[int, int]:
        x = int((float(point[0]) - origin[0]) / resolution * 5)
        y = 420 - int((float(point[1]) - origin[1]) / resolution * 5)
        return x, y

    trajectory = [screen(point) for point in trace["estimates"][:step+2:3, :2]]
    if len(trajectory) > 1:
        draw.line(trajectory, fill=(255, 226, 83), width=3)
    for point, color, radius in ((DEPOT_POSE[:2], (64, 196, 117), 7),
                                 (goal, (255, 166, 61), 7)):
        x, y = screen(point)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color,
                     outline=(12, 20, 29), width=2)
    estimate = trace["estimates"][min(step+1, len(trace["estimates"])-1)]
    x, y = screen(estimate[:2])
    sigma_m = math.sqrt(float(trace["pose_variance_frames"][index]))
    sigma_px = max(4, int(2 * sigma_m / resolution * 5))
    draw.ellipse((x-sigma_px, y-sigma_px, x+sigma_px, y+sigma_px),
                 outline=(89, 246, 247), width=2)
    draw.ellipse((x-5, y-5, x+5, y+5), fill=(89, 246, 247))
    return panel


def _frame(rendered: np.ndarray, trace: dict, step: int,
           goal: np.ndarray) -> Image.Image:
    canvas = Image.new("RGB", (1280, 720), (16, 24, 34))
    view = Image.fromarray(rendered).crop((150, 120, 810, 515))
    canvas.paste(view.resize((800, 600), Image.Resampling.BILINEAR), (0, 70))
    canvas.paste(_map_panel(trace, step, goal), (835, 140))
    draw = ImageDraw.Draw(canvas)
    index = min(step // 10, len(trace["phase_frames"]) - 1)
    phase = str(trace["phase_frames"][index])
    draw.text((24, 18), "WAREHOUSE COURIER  |  MuJoCo physical replay",
              font=_font(28), fill=(242, 247, 250))
    draw.text((835, 83), PHASE_LABELS.get(phase, phase), font=_font(22),
              fill=(255, 221, 130))
    known = float(np.mean(trace["map_frames"][index] != -1))
    sigma = math.sqrt(float(trace["pose_variance_frames"][index]))
    draw.text((836, 580), f"Known map: {known:.0%}    Goal: ({goal[0]:.1f}, {goal[1]:.1f})",
              font=_font(17), fill=(231, 237, 241))
    draw.text((836, 611), f"Pose uncertainty proxy: {sigma:.3f} m (1 sigma)",
              font=_font(16), fill=(145, 219, 230))
    draw.text((836, 642), "Green depot   Orange goal   Blue route   Yellow path",
              font=_font(14), fill=(195, 207, 214))
    draw.text((24, 685), f"Simulation time {step * COMMAND_DT:05.1f} s  |  Sensor-only navigation",
              font=_font(17), fill=(207, 219, 228))
    return canvas


def render_preview(*, seed: int, goal: np.ndarray) -> Path:
    trace = explore_trace(seed=seed, variant="simple", delivery_goal=goal,
                          record_visuals=True)
    if str(trace["status"]) != "DELIVERED_AND_RETURNED":
        raise RuntimeError(f"mission did not complete: {trace['status']}")
    OUTPUT.parent.mkdir(exist_ok=True)
    world = WarehouseWorld(seed=seed, variant="simple")
    frame_step = max(1, len(trace["commands"]) // 320)
    ffmpeg = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", "1280x720", "-framerate", "24",
        "-i", "-", "-an", "-c:v", "libx264", "-threads", "4",
        "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", str(OUTPUT),
    ], stdin=subprocess.PIPE)
    frames = 0
    with mujoco.Renderer(world.model, height=540, width=960) as renderer:
        for step, (left, right) in enumerate(trace["commands"]):
            world.drive(left=float(left), right=float(right), seconds=COMMAND_DT)
            if step % frame_step:
                continue
            renderer.update_scene(world.data, camera="overview")
            canvas = _frame(renderer.render(), trace, step, goal)
            if frames == 150:
                canvas.save(OUTPUT.with_name("courier_preview_frame.png"))
            assert ffmpeg.stdin is not None
            ffmpeg.stdin.write(np.asarray(canvas).tobytes())
            frames += 1
    assert ffmpeg.stdin is not None
    ffmpeg.stdin.close()
    if ffmpeg.wait(timeout=60) != 0 or frames < 300:
        raise RuntimeError(f"video encoding failed or yielded only {frames} frames")
    return OUTPUT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--goal-x", type=float, default=float(DEFAULT_DELIVERY_GOAL[0]))
    parser.add_argument("--goal-y", type=float, default=float(DEFAULT_DELIVERY_GOAL[1]))
    args = parser.parse_args()
    print(render_preview(seed=args.seed, goal=np.array([args.goal_x, args.goal_y])))


if __name__ == "__main__":
    main()
