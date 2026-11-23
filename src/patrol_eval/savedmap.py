"""The saved map that check-localization patrols on: the map of one repeat of the latest passing check-mapping run (ticket 47 follow-up).

check-mapping (tools/check_mapping.py) writes outputs/mapping/<time>/summary.json with the per-run results ("runs", key "<seed>.<repeat>")
and the maps in rep<k>/gen_s<seed>/slam_map.yaml. A seed passes there on the median overlap of its repeats (threshold in the summary),
so the representative map is the one of the median repeat. Only runs with the default SLAM and Nav2 settings count: an experiment
(--slam-params, --nav-params) is not a map of the default stack.
"""
import json
from pathlib import Path

DEFAULT_SLAM_PARAMS = "config/slam_patrol.yaml"
DEFAULT_NAV_PARAMS = "config/nav2_patrol.yaml"


def find_saved_map(mapping_root, seed):
    """Path of slam_map.yaml of the median repeat for this seed in the latest default-settings mapping folder that passed it, else None."""
    root = Path(mapping_root)
    for folder in sorted(root.glob("*"), reverse=True) if root.is_dir() else []:
        summary_file = folder / "summary.json"
        if not summary_file.exists():
            continue
        summary = json.loads(summary_file.read_text())
        if summary.get("slam_params") != DEFAULT_SLAM_PARAMS or summary.get("nav_params", DEFAULT_NAV_PARAMS) != DEFAULT_NAV_PARAMS:
            continue
        runs = sorted((r["overlap"], r["repeat"]) for r in summary.get("runs", {}).values() if r.get("seed") == int(seed) and "overlap" in r)
        if not runs:
            continue
        overlap, repeat = runs[(len(runs) - 1) // 2]
        slam_map = folder / f"rep{repeat}" / f"gen_s{seed}" / "slam_map.yaml"
        if overlap >= summary["threshold"] and slam_map.exists():
            return slam_map
    return None
