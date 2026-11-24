"""The saved map that check-localization patrols on: the map of one repeat of the latest passing check-mapping run (ticket 47 follow-up).

check-mapping (tools/check_mapping.py) writes outputs/mapping/<time>/summary.json with the per-run results ("runs", key "<seed>.<repeat>")
and the maps in rep<k>/gen_s<seed>/slam_map.yaml. A seed passes there on the median overlap of its repeats (threshold in the summary),
so the representative map is the one of the median repeat. Only runs with the default SLAM and Nav2 settings count: an experiment
(--slam-params, --nav-params) is not a map of the default stack.
"""
import json
from pathlib import Path

from patrol_eval.mapscore import seed_verdict

DEFAULT_SLAM_PARAMS = "config/slam_patrol.yaml"
DEFAULT_NAV_PARAMS = "config/nav2_patrol.yaml"


def write_summary(folder, threshold, repeats, slam_params, nav_params, overlaps, runs):
    """check-mapping's summary.json: the one writer of the schema that saved_map_in and find_saved_map read (a test round-trips both).
    overlaps: {seed: [overlap per repeat]}; runs: {"<seed>.<repeat>": row with seed, repeat and, when scored, overlap}."""
    (Path(folder) / "summary.json").write_text(json.dumps({"threshold": threshold, "repeats": repeats, "slam_params": slam_params,
                                                           "nav_params": nav_params, "overlaps": overlaps, "runs": runs}, indent=1) + "\n")


def saved_map_in(folder, seed, require_pass=True):
    """slam_map.yaml of the repeat closest to the median overlap of this seed in one check-mapping folder, else None.
    The median and the pass rule are check-mapping's own (patrol_eval.mapscore.seed_verdict), so a folder that passed the seed there passes here.
    With require_pass the seed must pass, and the chosen repeat is the one closest to the median among those that reach the threshold."""
    folder = Path(folder)
    summary_file = folder / "summary.json"
    if not summary_file.exists():
        return None
    summary = json.loads(summary_file.read_text())
    median, passed = seed_verdict(summary.get("overlaps", {}).get(str(seed), []), summary["threshold"])
    if require_pass and not passed:
        return None
    runs = [(abs(r["overlap"] - median), r["repeat"]) for r in summary.get("runs", {}).values()
            if r.get("seed") == int(seed) and "overlap" in r and (not require_pass or r["overlap"] >= summary["threshold"])]
    for _, repeat in sorted(runs):
        slam_map = folder / f"rep{repeat}" / f"gen_s{seed}" / "slam_map.yaml"
        if slam_map.exists():
            return slam_map
    return None


def find_saved_map(mapping_root, seed):
    """The map of the latest default-settings mapping folder that passed this seed (see saved_map_in), else None."""
    root = Path(mapping_root)
    for folder in sorted(root.glob("*"), reverse=True) if root.is_dir() else []:
        summary_file = folder / "summary.json"
        if not summary_file.exists():
            continue
        summary = json.loads(summary_file.read_text())
        if summary.get("slam_params") != DEFAULT_SLAM_PARAMS or summary.get("nav_params", DEFAULT_NAV_PARAMS) != DEFAULT_NAV_PARAMS:
            continue
        found = saved_map_in(folder, seed)
        if found:
            return found
    return None
