"""Render the industrial blocked-order preview from one replayable trace."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mobile_fusion.industrial.mapping import IndustrialGrid
from mobile_fusion.industrial.mission import DT, full_trace
from mobile_fusion.industrial.world import (
    INJECT_BLOCKAGE,
    IndustrialWorld,
    SECURE_DECK,
    START_PICKUP,
    START_UNLOAD,
)


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "outputs" / "industrial_preview.mp4"
TRACE_OUTPUT = ROOT / "outputs" / "industrial_preview_trace.npz"
FRAME_OUTPUT = ROOT / "outputs" / "industrial_preview_frame.png"
WIDTH, HEIGHT, FPS = 1280, 720, 24


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = ("/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf" if bold else
            "/usr/share/fonts/opentype/inter/InterDisplay-Medium.otf")
    return ImageFont.truetype(name, size)


def _stage(actions: np.ndarray, step: int) -> tuple[str, tuple[int, int, int]]:
    seen = set(map(int, actions[:step + 1]))
    if START_PICKUP not in seen:
        return "NAVIGATE TO PICKUP", (56, 189, 248)
    if SECURE_DECK not in seen:
        return "ROBOTIC LOAD TRANSFER", (250, 184, 58)
    if START_UNLOAD not in seen:
        if INJECT_BLOCKAGE in seen:
            return "BLOCKAGE DETECTED · REPLAN", (248, 113, 113)
        return "PAYLOAD SECURED · DELIVERING", (63, 211, 132)
    unload_step = int(np.flatnonzero(actions[:step + 1] == START_UNLOAD)[0])
    if step - unload_step < 100:          # the 10 s conveyor transfer
        return "CONVEYOR TRANSFER", (250, 184, 58)
    return "RETURN TO DEPOT", (166, 129, 255)


def _map_panel(grid: IndustrialGrid, trace: dict[str, np.ndarray], step: int,
               size: tuple[int, int] = (350, 300)) -> Image.Image:
    values = grid.values()
    rgb = np.empty((*values.shape, 3), dtype=np.uint8)
    rgb[:] = (25, 33, 45)
    rgb[values == 0] = (79, 91, 103)
    rgb[values == 1] = (229, 91, 82)
    panel = Image.fromarray(np.flipud(rgb)).resize(size, Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(panel)
    scale_x = size[0] / values.shape[1]
    scale_y = size[1] / values.shape[0]

    def screen(point: np.ndarray) -> tuple[int, int]:
        col = (float(point[0]) - grid.origin[0]) / grid.resolution
        row = (float(point[1]) - grid.origin[1]) / grid.resolution
        return int(col * scale_x), int(size[1] - row * scale_y)

    estimates = trace["estimates"]
    past = [screen(p) for p in estimates[:step + 2:4, :2]]
    if len(past) > 1:
        draw.line(past, fill=(89, 231, 246), width=3)
    future = [screen(p) for p in estimates[step + 1:min(len(estimates), step + 241):6, :2]]
    if len(future) > 1:
        draw.line(future, fill=(250, 204, 74), width=3)
    x, y = screen(estimates[min(step + 1, len(estimates) - 1), :2])
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(250, 250, 250),
                 outline=(13, 19, 28), width=2)
    return panel


def _timeline(draw: ImageDraw.ImageDraw, actions: np.ndarray, step: int) -> None:
    names = tuple(item for item in ((START_PICKUP, "PICK"), (SECURE_DECK, "SECURE"),
                                    (INJECT_BLOCKAGE, "BLOCK"), (START_UNLOAD, "UNLOAD"))
                  if item[0] != INJECT_BLOCKAGE or INJECT_BLOCKAGE in actions)
    x0, y = 30, 675
    draw.line((x0, y, 1250, y), fill=(76, 91, 107), width=4)
    completed = set(map(int, actions[:step + 1]))
    for index, (code, label) in enumerate(names):
        x = x0 + 120 + index * (855 // max(1, len(names) - 1))
        color = (70, 220, 143) if code in completed else (91, 103, 118)
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color)
        draw.text((x - 30, y - 34), label, font=_font(13, bold=True), fill=color)


def _compose(overview: np.ndarray, follow: np.ndarray, grid: IndustrialGrid,
             trace: dict[str, np.ndarray], step: int, sensor,
             order_label: str = "PICKUP → BAY A") -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (11, 17, 25))
    canvas.paste(Image.fromarray(overview).resize((860, 484), Image.Resampling.LANCZOS),
                 (20, 72))
    # The inset sits over the empty top-left wall, never over docks or bays.
    follow_image = Image.fromarray(follow).resize((272, 153), Image.Resampling.LANCZOS)
    canvas.paste(follow_image, (28, 108))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((24, 104, 303, 264), outline=(234, 193, 79), width=3)
    draw.rectangle((20, 72, 880, 556), outline=(48, 61, 77), width=2)
    draw.text((34, 82), "OVERVIEW · PHYSICAL REPLAY", font=_font(14, bold=True),
              fill=(220, 229, 238))
    draw.text((36, 114), "AMR FOLLOW", font=_font(13, bold=True), fill=(255, 224, 132))

    stage, stage_color = _stage(trace["station_actions"], step)
    draw.text((24, 18), "WAREHOUSE COURIER", font=_font(28, bold=True),
              fill=(244, 247, 250))
    draw.text((350, 24), "MUJOCO · SENSOR-ONLY NAVIGATION · COMMAND REPLAY",
              font=_font(14, bold=True), fill=(126, 151, 177))
    draw.rounded_rectangle((900, 20, 1255, 57), radius=8, fill=(27, 37, 50))
    draw.text((918, 29), stage, font=_font(15, bold=True), fill=stage_color)

    canvas.paste(_map_panel(grid, trace, step), (905, 102))
    draw.rectangle((905, 102, 1255, 402), outline=(55, 70, 87), width=2)
    draw.text((918, 80), "LIVE OCCUPANCY + ACTIVE ROUTE", font=_font(13, bold=True),
              fill=(170, 189, 207))
    draw.text((916, 420), f"ORDER     {order_label}", font=_font(16, bold=True),
              fill=(237, 242, 246))
    load = "SECURED 1.2 kg" if sensor.load_mass > 0.1 else "EMPTY"
    draw.text((916, 454), f"DECK      {load}", font=_font(15),
              fill=(81, 220, 153) if sensor.load_mass > 0.1 else (168, 181, 194))
    visible_station = sensor.station_ids[0].upper() if sensor.station_ids else "—"
    draw.text((916, 486), f"BEACON    {visible_station}", font=_font(15), fill=(168, 181, 194))
    draw.text((916, 518), f"SIM TIME  {step * DT:6.1f} s", font=_font(15), fill=(168, 181, 194))
    draw.text((24, 580), "Cyan: estimated path   Yellow: active route   Red: occupied",
              font=_font(15), fill=(164, 181, 197))
    draw.text((24, 612), "Result is scored later from fresh MuJoCo body poses and contacts",
              font=_font(15), fill=(164, 181, 197))
    _timeline(draw, trace["station_actions"], step)
    return canvas


def render_preview(seed: int = 73) -> dict[str, object]:
    trace = full_trace(seed=seed, scenario="blocked", order="bay_a", policy="risk")
    OUTPUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(TRACE_OUTPUT, **trace)
    world = IndustrialWorld(seed=seed, scenario="blocked")
    return _render(trace, world, output=OUTPUT, frame_output=FRAME_OUTPUT,
                   order_label="PICKUP → BAY A")


def render_final(seed: int = 73) -> dict[str, object]:
    """Ticket 20: one continuous traffic order plus highlight stills."""
    trace = full_trace(seed=seed, scenario="traffic", order="bay_a", policy="risk")
    output = ROOT / "outputs" / "industrial_final.mp4"
    output.parent.mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "outputs" / "industrial_final_trace.npz", **trace)
    actions = np.asarray(trace["station_actions"])
    highlights = {}
    for code, name in ((START_PICKUP, "pickup"), (START_UNLOAD, "unload")):
        hits = np.flatnonzero(actions == code)
        if len(hits):
            highlights[int(hits[0]) + 40] = ROOT / "outputs" / f"industrial_final_{name}.png"
    return _render(trace, IndustrialWorld(seed=seed, scenario="traffic"), output=output,
                   frame_output=ROOT / "outputs" / "industrial_final_frame.png",
                   order_label="PICKUP → BAY A · TRAFFIC", highlights=highlights)


def render_generated(*, seed: int, family: str, order: str,
                     policy: str) -> dict[str, object]:
    """Render one generated-warehouse (v2) order from its replayable trace."""
    from mobile_fusion.industrial.generated import GeneratedIndustrialWorld, generate_world
    from mobile_fusion.industrial.generated_mission import run_generated_mission

    spec = generate_world(seed=seed, family=family)
    trace = run_generated_mission(spec=spec, order=order, policy=policy,
                                  late_blockage=False)
    stem = f"generated_{family}_{seed}_{order}_{policy}"
    output = ROOT / "outputs" / f"{stem}.mp4"
    output.parent.mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "outputs" / f"{stem}_trace.npz", **trace)
    label = f"PICKUP → {order.replace('_', ' ').upper()} · {policy.upper()}"
    return _render(trace, GeneratedIndustrialWorld(spec), output=output,
                   frame_output=ROOT / "outputs" / f"{stem}_frame.png",
                   order_label=label)


def _render(trace: dict[str, np.ndarray], world: IndustrialWorld, *, output: Path,
            frame_output: Path, order_label: str,
            highlights: dict[int, Path] | None = None) -> dict[str, object]:
    highlights = dict(highlights or {})
    sensor = world.observe()
    grid = IndustrialGrid()
    grid.integrate(trace["estimates"][0], sensor)
    # Floor division keeps at least ~380 frames, even for shorter missions.
    stride = max(1, len(trace["commands"]) // 380)
    process = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
        "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
        "-threads", "4", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", str(output),
    ], stdin=subprocess.PIPE)
    frames = 0
    with mujoco.Renderer(world.model, height=540, width=960) as renderer:
        for step, ((left, right), action) in enumerate(zip(
                trace["commands"], trace["station_actions"], strict=True)):
            world.step(left=float(left), right=float(right), station_action=int(action),
                       seconds=float(trace["dt"]))
            sensor = world.observe()
            if step % 10 == 0:
                grid.integrate(trace["estimates"][step + 1], sensor)
            highlight = highlights.pop(step, None)
            if step % stride and highlight is None:
                continue
            renderer.update_scene(world.data, camera="overview")
            overview = renderer.render().copy()
            renderer.update_scene(world.data, camera="follow")
            follow = renderer.render().copy()
            frame = _compose(overview, follow, grid, trace, step, sensor, order_label)
            if highlight is not None:
                frame.save(highlight)
                if step % stride:
                    continue
            if frames == 180:
                frame.save(frame_output)
            assert process.stdin is not None
            process.stdin.write(np.asarray(frame).tobytes())
            frames += 1
    assert process.stdin is not None
    process.stdin.close()
    if process.wait(timeout=120) != 0 or frames < 300:
        raise RuntimeError(f"industrial preview failed or produced only {frames} frames")
    return {"video": str(output), "frames": frames, "status": str(trace["status"])}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-seed", type=int,
                        help="render a generated (v2) warehouse instead of the blocked order")
    parser.add_argument("--family", default="cross", choices=("parallel", "cross", "islands"))
    parser.add_argument("--order", default="bay_a", choices=("bay_a", "bay_c"))
    parser.add_argument("--policy", default="risk", choices=("baseline", "risk"))
    parser.add_argument("--final", action="store_true",
                        help="render the ticket-20 final demo (traffic order)")
    args = parser.parse_args()
    if args.final:
        print(render_final())
    elif args.generated_seed is None:
        print(render_preview())
    else:
        print(render_generated(seed=args.generated_seed, family=args.family,
                               order=args.order, policy=args.policy))
