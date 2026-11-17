"""Draw the README results figure from the committed held-out evidence.

Dumbbell chart: for every held-out world/order where both policies delivered,
the closest true approach to any obstacle (fresh MuJoCo replay) for the
baseline and the risk-aware policy. Light and dark variants for GitHub.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "outputs" / "generated_benchmark" / "heldout" / "report.json"
MEDIA = ROOT / "docs" / "media"
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-{}.otf"
# Validated categorical slots 1-2 (blue, orange) per mode; see dataviz palette.
THEMES = {
    "light": {"surface": "#fcfcfb", "text": "#0b0b0b", "muted": "#52514e",
              "grid": "#e4e3df", "link": "#c9c8c3", "risk": "#2a78d6", "base": "#eb6834"},
    "dark": {"surface": "#1a1a19", "text": "#f2f1ee", "muted": "#a9a8a3",
             "grid": "#30302e", "link": "#4a4a47", "risk": "#3987e5", "base": "#d95926"},
}
SCALE = 2


def _font(size: int, weight: str = "Medium") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT.format(weight), size * SCALE)


def paired_clearances() -> list[tuple[float, float]]:
    report = json.loads(REPORT.read_text())
    pairs: dict[tuple, dict] = {}
    for case in report["cases"]:
        pairs.setdefault((case["seed"], case["order"]), {})[case["policy"]] = case
    rows = [(p["baseline"]["clearance_m"], p["risk"]["clearance_m"])
            for p in pairs.values()
            if p["baseline"]["success"] and p["risk"]["success"]]
    return sorted(rows, key=lambda row: row[1] - row[0])


def draw(theme: dict, rows: list[tuple[float, float]], output: Path) -> None:
    width, height = 900, 560
    left, right, top, bottom = 70, 40, 112, 66
    image = Image.new("RGB", (width * SCALE, height * SCALE), theme["surface"])
    draw = ImageDraw.Draw(image)

    def s(value: float) -> int:
        return int(round(value * SCALE))

    x_max = 0.35
    def x(value: float) -> float:
        return left + (width - left - right) * value / x_max

    row_h = (height - top - bottom) / len(rows)
    def y(index: int) -> float:
        return top + row_h * (index + 0.5)

    draw.text((s(left - 46), s(22)), "Closest approach to obstacles, held-out worlds",
              font=_font(20, "Bold"), fill=theme["text"])
    draw.text((s(left - 46), s(50)),
              f"{len(rows)} paired orders where both policies delivered · "
              "fresh MuJoCo replay · higher is safer",
              font=_font(13), fill=theme["muted"])
    # Legend (identity never by colour alone: dot + label).
    lx = left - 46
    for label, key in (("Baseline (shortest feasible)", "base"), ("Risk-aware", "risk")):
        draw.ellipse((s(lx), s(80), s(lx + 10), s(90)), fill=theme[key])
        draw.text((s(lx + 16), s(76)), label, font=_font(13), fill=theme["text"])
        lx += 16 + draw.textlength(label, font=_font(13)) / SCALE + 26

    for tick in np.arange(0.0, x_max + 1e-9, 0.05):
        draw.line((s(x(tick)), s(top - 6), s(x(tick)), s(height - bottom)),
                  fill=theme["grid"], width=s(1))
        label = f"{tick:.2f}"
        draw.text((s(x(tick) - draw.textlength(label, font=_font(12)) / SCALE / 2),
                   s(height - bottom + 8)), label, font=_font(12), fill=theme["muted"])
    axis = "minimum true clearance (m)"
    draw.text((s((left + width - right) / 2 - draw.textlength(axis, font=_font(13)) / SCALE / 2),
               s(height - bottom + 28)), axis, font=_font(13), fill=theme["muted"])

    radius = 4.5
    for index, (base, risk) in enumerate(rows):
        yy = y(index)
        draw.line((s(x(base)), s(yy), s(x(risk)), s(yy)), fill=theme["link"], width=s(2))
        for value, key in ((base, "base"), (risk, "risk")):
            draw.ellipse((s(x(value) - radius - 1.5), s(yy - radius - 1.5),
                          s(x(value) + radius + 1.5), s(yy + radius + 1.5)),
                         fill=theme["surface"])
            draw.ellipse((s(x(value) - radius), s(yy - radius),
                          s(x(value) + radius), s(yy + radius)), fill=theme[key])

    base_median = float(np.median([b for b, _ in rows]))
    risk_median = float(np.median([r for _, r in rows]))
    gain = float(np.median([r - b for b, r in rows]))
    for value, key, text in ((base_median, "base", f"median {base_median:.2f}"),
                             (risk_median, "risk", f"median {risk_median:.2f}")):
        draw.line((s(x(value)), s(top - 6), s(x(value)), s(height - bottom)),
                  fill=theme[key], width=s(1))
        draw.text((s(x(value) + 5), s(top - 8)), text, font=_font(12, "Bold"),
                  fill=theme["text"])
    note = f"median paired gain +{gain:.3f} m"
    draw.text((s(width - right - draw.textlength(note, font=_font(13, "Bold")) / SCALE),
               s(80)), note, font=_font(13, "Bold"), fill=theme["text"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, optimize=True)


def main() -> None:
    rows = paired_clearances()
    for name, theme in THEMES.items():
        draw(theme, rows, MEDIA / f"heldout_clearance_{name}.png")
    print(f"{len(rows)} pairs -> {MEDIA}")


if __name__ == "__main__":
    main()
