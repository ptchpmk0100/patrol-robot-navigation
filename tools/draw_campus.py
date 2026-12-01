#!/usr/bin/env python3
"""Draw a labelled top-down review image from the campus layout data."""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_worlds import campus  # noqa: E402

PX_PER_M = 12
MARGIN = 24
LEGEND_W = 250
COLOURS = {"building": "#9b795e", "paved": "#aaa8a2", "parking": "#666a70",
           "lawn": "#64a553", "pond": "#4d9bd1", "dropout": "#d85c71", "ramp": "#e0ad4f",
           "gnss_route": "#2155c7"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/campus/layout.png")
    args = parser.parse_args()
    md = campus.build_world().metadata
    xmin, ymin, xmax, ymax = md["bounds"]
    plot_w, plot_h = round((xmax - xmin) * PX_PER_M), round((ymax - ymin) * PX_PER_M)
    image = Image.new("RGB", (plot_w + 2 * MARGIN + LEGEND_W, plot_h + 2 * MARGIN), "#f4f1e8")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    def xy(point):
        return (MARGIN + round((point[0] - xmin) * PX_PER_M), MARGIN + round((ymax - point[1]) * PX_PER_M))

    def polygon(points, fill, outline="#30343a", width=1):
        draw.polygon([xy(p) for p in points], fill=fill, outline=outline)
        if width > 1:
            draw.line([xy(p) for p in points + points[:1]], fill=outline, width=width)

    draw.rectangle((MARGIN, MARGIN, MARGIN + plot_w, MARGIN + plot_h), fill="#d5cda9", outline="#20242a", width=2)
    for paved in md["paved_areas"]:
        polygon(paved["polygon"], COLOURS["paved"])
    for keepout in md["keepouts"]:
        polygon(keepout["polygon"], COLOURS[keepout["kind"]], width=2)
        cx = sum(p[0] for p in keepout["polygon"]) / len(keepout["polygon"])
        cy = sum(p[1] for p in keepout["polygon"]) / len(keepout["polygon"])
        draw.text(xy((cx, cy)), keepout["name"], fill="#102018", font=font, anchor="mm")
    polygon(md["parking"]["polygon"], COLOURS["parking"], width=2)
    for bay in md["parking"]["bays"]:
        x, y = bay["center"]
        w, h = bay["size"]
        polygon([[x - w / 2, y - h / 2], [x + w / 2, y - h / 2],
                 [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]], None, "#f5f2d8")
    draw.text(xy((0, -5.5)), "visitor parking · 2.5 m bays", fill="white", font=font, anchor="mm")
    for building in md["buildings"]:
        polygon(building["polygon"], COLOURS["building"], width=2)
        cx = sum(p[0] for p in building["polygon"]) / 4
        cy = sum(p[1] for p in building["polygon"]) / 4
        draw.text(xy((cx, cy)), building["name"], fill="white", font=font, anchor="mm")
    for ramp in md["ramp_surfaces"]:
        cx, cy = ramp["pose"][:2]
        horizontal = ramp["size"][0] * abs(__import__("math").cos(ramp["pose"][4]))
        polygon([[cx - horizontal / 2, cy - ramp["size"][1] / 2], [cx + horizontal / 2, cy - ramp["size"][1] / 2],
                 [cx + horizontal / 2, cy + ramp["size"][1] / 2], [cx - horizontal / 2, cy + ramp["size"][1] / 2]],
                COLOURS["ramp"], width=2)
        draw.text(xy((cx, cy)), ramp["name"].removeprefix("campus_ramp_"), fill="#32220b", font=font, anchor="mm")
    for entrance in md["entrances"]:
        p = xy(entrance["position"])
        draw.ellipse((p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4), fill="#ffb000", outline="#1c1c1c")
        draw.text((p[0] + 6, p[1] - 8), entrance["name"], fill="#181818", font=font)
    gnss_route = next(route for route in md["planned_routes"] if route["name"] == "gnss_check")
    draw.line([xy(point) for point in gnss_route["waypoints"]], fill=COLOURS["gnss_route"], width=3, joint="curve")
    draw.text(xy(gnss_route["waypoints"][0]), "GNSS start", fill=COLOURS["gnss_route"], font=font, anchor="mb")
    for zone in md["gnss_dropout_zones"]:
        polygon(zone["polygon"], None, COLOURS["dropout"], width=3)
        cx = sum(p[0] for p in zone["polygon"]) / len(zone["polygon"])
        cy = sum(p[1] for p in zone["polygon"]) / len(zone["polygon"])
        draw.text(xy((cx, cy)), "GNSS", fill=COLOURS["dropout"], font=font, anchor="mm")

    bar_start = xy((xmin + 2, ymin + 2))
    bar_end = xy((xmin + 12, ymin + 2))
    draw.line((bar_start, bar_end), fill="#101010", width=5)
    draw.line((bar_start[0], bar_start[1] - 5, bar_start[0], bar_start[1] + 5), fill="#101010", width=2)
    draw.line((bar_end[0], bar_end[1] - 5, bar_end[0], bar_end[1] + 5), fill="#101010", width=2)
    draw.text(((bar_start[0] + bar_end[0]) // 2, bar_start[1] - 15), "10 m", fill="#101010", font=font, anchor="mm")

    lx = MARGIN + plot_w + 24
    draw.text((lx, MARGIN), "CAMPUS DRAFT", fill="#15191e", font=font)
    draw.text((lx, MARGIN + 18), "70 x 50 m - ENU", fill="#303840", font=font)
    for i, (label, colour) in enumerate((("building", COLOURS["building"]), ("paved path", COLOURS["paved"]),
                                         ("ramp", COLOURS["ramp"]), ("parking", COLOURS["parking"]),
                                         ("lawn keep-out", COLOURS["lawn"]), ("pond keep-out", COLOURS["pond"]),
                                         ("GNSS dropout", COLOURS["dropout"]), ("GNSS check route", COLOURS["gnss_route"]))):
        y = MARGIN + 52 + i * 24
        draw.rectangle((lx, y, lx + 16, y + 16), fill=colour, outline="#333333")
        draw.text((lx + 24, y + 2), label, fill="#202428", font=font)
    draw.text((lx, MARGIN + 238), "Planned entrance routes:", fill="#15191e", font=font)
    for i, route in enumerate(md["planned_routes"]):
        draw.text((lx, MARGIN + 258 + i * 38), f'{i + 1}. {route["name"]}\n   {route["from"]} -> {route["to"]}', fill="#303840", font=font)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out)
    print(f"draw-campus: wrote {args.out} ({image.width}x{image.height})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
