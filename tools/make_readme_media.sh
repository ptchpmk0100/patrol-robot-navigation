#!/usr/bin/env bash
# Build README media from rendered demos (run the GPU renders first:
# make industrial-final-demo generated-preview industrial-preview real-scan-replay).
set -euo pipefail
cd "$(dirname "$0")/.."
media=docs/media
mkdir -p "$media"

gif() {  # input, output, width, fps
  ffmpeg -y -loglevel error -i "$1" \
    -vf "fps=$4,scale=$3:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" \
    "$2"
}

gif outputs/industrial_final.mp4 "$media/final_demo.gif" 760 10
gif outputs/generated_cross_9011_bay_a_risk.mp4 "$media/generated_risk.gif" 560 8
gif outputs/industrial_preview.mp4 "$media/blockage_replan.gif" 560 8
cp outputs/industrial_final.mp4 "$media/final_demo.mp4"
cp outputs/industrial_final_pickup.png "$media/final_pickup.png"
cp outputs/industrial_final_unload.png "$media/final_unload.png"
cp outputs/real_scan_intel.png "$media/real_scan_intel.png"
cp outputs/real_scan_intel_odometry.png "$media/real_scan_intel_odometry.png"
.venv/bin/python tools/make_readme_figures.py
ls -la "$media"
