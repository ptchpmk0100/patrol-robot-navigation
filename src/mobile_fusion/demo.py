"""CPU-only 2D visualization of one simulated localization rollout."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mobile_fusion.benchmark import position_rmse
from mobile_fusion.experiment import run_trial
from mobile_fusion.world import MARKERS


WIDTH, HEIGHT = 960, 600
FPS, FRAMES = 20, 600
ROOT = Path(__file__).resolve().parents[2]
COLORS = {"truth": "#4DDDD0", "odometry": "#F6B75A", "fusion": "#B89AFF"}


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def pixel(point: np.ndarray) -> tuple[int, int]:
    return int(325 + point[0] * 139), int(300 - point[1] * 139)


def ellipse_points(mean: np.ndarray, covariance: np.ndarray) -> list[tuple[int, int]]:
    values, vectors = np.linalg.eigh(covariance[:2, :2])
    radii = np.sqrt(np.maximum(values, 0) * 5.991)
    return [pixel(mean[:2] + vectors @ (radii * np.array([math.cos(a), math.sin(a)])))
            for a in np.linspace(0, 2 * math.pi, 65)]


def render_frame(index: int, odometry, fusion) -> bytes:
    frame = Image.new("RGB", (WIDTH, HEIGHT), "#0D1423")
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((24, 24, 625, 576), radius=18, fill="#152138", outline="#354863", width=2)
    draw.rounded_rectangle((649, 24, 936, 576), radius=18, fill="#152138", outline="#354863", width=2)
    draw.rectangle((47, 52, 603, 548), outline="#526780", width=3)
    for marker in MARKERS:
        x, y = pixel(marker)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#F1E68A")
    paths = ((odometry.estimate, COLORS["odometry"], 3),
             (fusion.truth, COLORS["truth"], 4),
             (fusion.estimate, COLORS["fusion"], 3))
    for path, color, width in paths:
        points = [pixel(p) for p in path[:index + 1]]
        if len(points) > 1:
            draw.line(points, fill=color, width=width, joint="curve")
    if index:
        draw.line(ellipse_points(fusion.estimate[index], fusion.covariance[index]),
                  fill=COLORS["fusion"], width=2, joint="curve")
    for path, color, radius in ((fusion.truth, COLORS["truth"], 7),
                                (odometry.estimate, COLORS["odometry"], 5),
                                (fusion.estimate, COLORS["fusion"], 6)):
        x, y = pixel(path[index])
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
    time_s = float(fusion.timestamps[index])
    dropout = 22 <= time_s < 32
    draw.text((672, 48), "ROVER LOCALIZATION", font=font(20), fill="#F0F4FF")
    draw.text((672, 87), f"Seed 73  |  {time_s:04.1f} / 60 s", font=font(16), fill="#BFCBE0")
    draw.line((673, 122, 911, 122), fill="#455775", width=2)
    for row, (label, color) in enumerate((("MuJoCo truth", COLORS["truth"]),
                                          ("Wheel odometry", COLORS["odometry"]),
                                          ("EKF + IMU + markers", COLORS["fusion"]))):
        y = 153 + row * 39
        draw.line((675, y + 10, 703, y + 10), fill=color, width=4)
        draw.text((714, y), label, font=font(15), fill="#E5EBF7")
    draw.line((673, 283, 911, 283), fill="#455775", width=2)
    odom_error = np.linalg.norm(odometry.estimate[index, :2] - fusion.truth[index, :2])
    fused_error = np.linalg.norm(fusion.estimate[index, :2] - fusion.truth[index, :2])
    draw.text((675, 304), "POSITION ERROR", font=font(15), fill="#BFCBE0")
    draw.text((675, 333), f"Odom  {odom_error:.3f} m", font=font(19), fill=COLORS["odometry"])
    draw.text((675, 367), f"EKF     {fused_error:.3f} m", font=font(19), fill=COLORS["fusion"])
    status = "MARKERS OFF" if dropout else "MARKERS ON"
    status_color = "#F6B75A" if dropout else "#7BE0AD"
    draw.rounded_rectangle((674, 422, 910, 463), radius=8, fill="#263752")
    draw.text((689, 433), status, font=font(16), fill=status_color)
    draw.text((674, 491), "22–32 s: forced marker dropout", font=font(13), fill="#BFCBE0")
    draw.text((674, 523), "Ellipse: 95% EKF XY region", font=font(13), fill="#BFCBE0")
    return frame.tobytes()


def make_video(output: Path) -> dict:
    output = output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("demo output must stay inside the project folder")
    output.parent.mkdir(parents=True, exist_ok=True)
    odometry = run_trial(seed=73, mode="odometry")
    fusion = run_trial(seed=73, mode="markers")
    if not np.array_equal(odometry.truth, fusion.truth):
        raise RuntimeError("comparison paths came from different simulator trajectories")
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate",
               str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
               "-threads", "2", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags",
               "+faststart", str(output)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in range(FRAMES):
            index = round(frame * (len(fusion.timestamps) - 1) / (FRAMES - 1))
            process.stdin.write(render_frame(index, odometry, fusion))
        process.stdin.close()
        error = process.stderr.read().decode("utf-8", errors="replace")
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {error}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    return {"output": str(output), "duration_s": FRAMES / FPS,
            "odometry_rmse_m": position_rmse(odometry.truth, odometry.estimate),
            "fusion_rmse_m": position_rmse(fusion.truth, fusion.estimate)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(make_video(args.out))


if __name__ == "__main__":
    main()
