"""find_saved_map (ticket 47 follow-up): the saved map check-localization uses must come from the current check-mapping output
(summary.json with overlaps and runs, maps in rep<k>/gen_s<seed>/), from a run with the default SLAM and Nav2 settings that passed on its median."""
import json

from patrol_eval.savedmap import find_saved_map, saved_map_in, write_summary

DEFAULT_SLAM, DEFAULT_NAV = "config/slam_patrol.yaml", "config/nav2_patrol.yaml"


def mapping_folder(root, name, overlaps_by_seed, threshold=0.85, slam=DEFAULT_SLAM, nav=DEFAULT_NAV, write_maps=True):
    folder = root / name
    runs = {}
    for seed, overlaps in overlaps_by_seed.items():
        for repeat, overlap in enumerate(overlaps):
            runs[f"{seed}.{repeat}"] = {"seed": int(seed), "repeat": repeat, "overlap": overlap}
            if write_maps:
                d = folder / f"rep{repeat}" / f"gen_s{seed}"
                d.mkdir(parents=True)
                (d / "slam_map.yaml").write_text("image: slam_map.pgm\n")
    folder.mkdir(parents=True, exist_ok=True)
    # the writer of check-mapping's summary.json is the one the reader is tested against: a change of schema in one breaks these tests
    write_summary(folder, threshold, 3, slam, nav or "config/nav2_patrol.yaml", {int(k): v for k, v in overlaps_by_seed.items()}, runs)
    if nav is None:                       # an older summary without the key
        data = json.loads((folder / "summary.json").read_text())
        del data["nav_params"]
        (folder / "summary.json").write_text(json.dumps(data))
    return folder


def test_takes_the_map_of_the_median_repeat(tmp_path):
    folder = mapping_folder(tmp_path, "20261120-013648", {"2": [0.95, 0.90, 0.86]})
    assert find_saved_map(tmp_path, 2) == folder / "rep1" / "gen_s2" / "slam_map.yaml"


def test_a_seed_whose_median_is_below_the_threshold_is_skipped_for_an_older_passing_folder(tmp_path):
    old = mapping_folder(tmp_path, "20261119-100000", {"2": [0.90, 0.91, 0.92]})
    mapping_folder(tmp_path, "20261120-100000", {"2": [0.95, 0.80, 0.70]})
    assert find_saved_map(tmp_path, 2) == old / "rep1" / "gen_s2" / "slam_map.yaml"


def test_the_latest_passing_folder_wins(tmp_path):
    mapping_folder(tmp_path, "20261119-100000", {"2": [0.90, 0.91, 0.92]})
    new = mapping_folder(tmp_path, "20261121-100000", {"2": [0.88, 0.89, 0.90]})
    assert find_saved_map(tmp_path, 2) == new / "rep1" / "gen_s2" / "slam_map.yaml"


def test_a_run_with_experiment_settings_is_not_a_saved_map_of_the_default_stack(tmp_path):
    old = mapping_folder(tmp_path, "20261119-100000", {"2": [0.90, 0.91, 0.92]})
    mapping_folder(tmp_path, "20261121-100000", {"2": [0.95, 0.96, 0.97]}, nav="experiments/nav/hybrid_rs_planner.yaml")
    mapping_folder(tmp_path, "20261122-100000", {"2": [0.95, 0.96, 0.97]}, slam="experiments/slam/noloop.yaml")
    assert find_saved_map(tmp_path, 2) == old / "rep1" / "gen_s2" / "slam_map.yaml"


def test_a_summary_without_nav_params_counts_as_the_default(tmp_path):
    folder = mapping_folder(tmp_path, "20261120-013648", {"3": [0.92, 0.90, 0.88]}, nav=None)
    assert find_saved_map(tmp_path, 3) == folder / "rep1" / "gen_s3" / "slam_map.yaml"


def test_a_missing_map_file_or_summary_or_seed_gives_none(tmp_path):
    mapping_folder(tmp_path, "20261120-100000", {"2": [0.9, 0.9, 0.9]}, write_maps=False)
    (tmp_path / "20261121-100000").mkdir()          # an unfinished run: no summary.json
    assert find_saved_map(tmp_path, 2) is None
    assert find_saved_map(tmp_path, 4) is None
    assert find_saved_map(tmp_path / "nowhere", 2) is None


def test_an_even_number_of_repeats_passes_on_the_mean_of_the_two_middle_overlaps_like_check_mapping(tmp_path):
    # median (0.84 + 0.90) / 2 = 0.87 passes 0.85 although the lower middle value 0.84 alone would not
    folder = mapping_folder(tmp_path, "20261120-013648", {"2": [0.80, 0.84, 0.90, 0.95]})
    assert find_saved_map(tmp_path, 2) == folder / "rep2" / "gen_s2" / "slam_map.yaml"


def test_a_failed_run_without_an_overlap_does_not_change_the_median(tmp_path):
    folder = mapping_folder(tmp_path, "20261120-013648", {"2": [0.95, 0.90, 0.86]})
    summary = json.loads((folder / "summary.json").read_text())
    summary["runs"]["2.3"] = {"seed": 2, "repeat": 3, "missed_waypoints": [7]}
    (folder / "summary.json").write_text(json.dumps(summary))
    assert find_saved_map(tmp_path, 2) == folder / "rep1" / "gen_s2" / "slam_map.yaml"


def test_an_explicit_folder_of_the_current_layout_gives_its_median_map_whatever_its_settings(tmp_path):
    folder = mapping_folder(tmp_path, "20261121-100000", {"2": [0.95, 0.90, 0.80]}, nav="experiments/nav/hybrid_rs_planner.yaml")
    assert saved_map_in(folder, 2) == folder / "rep1" / "gen_s2" / "slam_map.yaml"
    assert saved_map_in(folder, 3) is None
