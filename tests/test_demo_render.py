"""Demo video rendering (ticket F2d): alignment of camera frames, ground-truth track and logged scan / plan by simulation time."""
import json
import math

import numpy as np
import pytest
from PIL import Image

from patrol_worlds import demo


def write_record(path, rows):
    with open(path, "w") as f:
        f.write(json.dumps({"type": "header", "schema": 1}) + "\n")
        for t, x, y, yaw in rows:
            q = [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]
            f.write(json.dumps({"type": "pose", "t": t, "poses": {"patrol_bot": [x, y, 0.16, *q], "box": [9, 9, 0, 0, 0, 0, 1]}}) + "\n")


def test_the_track_has_time_position_yaw_and_path_length(tmp_path):
    p = tmp_path / "rec.jsonl"
    write_record(p, [(0.0, 0.0, 0.0, 0.0), (1.0, 3.0, 0.0, 0.0), (2.0, 3.0, 4.0, math.pi / 2)])
    tr = demo.load_track(p)
    assert tr["t"].tolist() == [0.0, 1.0, 2.0] and tr["x"].tolist() == [0.0, 3.0, 3.0]
    assert tr["yaw"][2] == pytest.approx(math.pi / 2) and tr["dist"].tolist() == pytest.approx([0.0, 3.0, 7.0])


def test_nearest_index_picks_the_closest_time():
    ts = np.array([0.0, 1.0, 2.0, 4.0])
    assert [demo.nearest(ts, t) for t in (-1.0, 0.4, 0.6, 2.9, 3.1, 9.0)] == [0, 0, 1, 2, 3, 3]


def test_the_latest_item_not_later_than_t_is_used_but_not_a_stale_one():
    items = [(1.0, "a"), (2.0, "b"), (5.0, "c")]
    assert demo.latest(items, 2.5, max_age=1.0) == "b"
    assert demo.latest(items, 4.0, max_age=1.0) is None             # "b" is 2 s old: no scan is better than a wrong one
    assert demo.latest(items, 0.5, max_age=1.0) is None


def test_overlay_log_is_split_into_scans_and_plans_in_world_coordinates(tmp_path):
    p = tmp_path / "overlay.jsonl"
    p.write_text(json.dumps({"k": "scan", "t": 1.0, "a0": -3.14, "da": 0.0175, "r": [1.0, -1.0, 2.5]}) + "\n"
                 + json.dumps({"k": "plan", "t": 1.5, "frame": "map", "pts": [[0.0, 0.0], [1.0, 2.0]]}) + "\n")
    scans, plans = demo.load_overlay(p, start_xy=(10.0, -5.0))
    assert scans[0][0] == 1.0 and scans[0][1]["ranges"].tolist() == [1.0, -1.0, 2.5]
    assert plans[0][0] == 1.5 and plans[0][1].tolist() == [[10.0, -5.0], [11.0, -3.0]]      # the map frame starts at the robot: world = map + start


def test_the_chase_camera_follows_the_robot_pose():
    pose = demo.chase_pose(2.0, 1.0, math.pi / 2)                   # robot at (2, 1) facing +y; camera 2.6 m behind (south) and 1.5 m above the chassis
    assert pose[:3] == pytest.approx((2.0, 1.0 - 2.6, 0.16 + 1.5)) and pose[4] == pytest.approx(0.42) and pose[5] == pytest.approx(math.pi / 2)


def test_overlay_coverage_counts_changed_pixels(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (100, 100), (10, 10, 10)).save(a)
    im = Image.new("RGB", (100, 100), (10, 10, 10))
    for x in range(10):
        for y in range(10):
            im.putpixel((x, y), (255, 0, 0))
    im.save(b)
    assert demo.overlay_coverage(a, b) == pytest.approx(0.01)


def test_a_camera_stream_that_ended_earlier_gives_no_frame_instead_of_a_frozen_one():
    ts = np.array([0.0, 0.1, 0.2, 0.3])
    assert demo.nearest_within(ts, 0.22, max_dt=0.2) == 2
    assert demo.nearest_within(ts, 9.0, max_dt=0.2) is None
    assert demo.nearest_within(np.array([]), 1.0, max_dt=0.2) is None


def test_frames_are_listed_in_time_order_even_if_the_recorder_wrote_them_out_of_order(tmp_path):
    (tmp_path / "frames.jsonl").write_text('{"i": 1, "t": 0.2}\n{"i": 0, "t": 0.1}\n{"i": 2, "t": 0.3}\n')
    got = demo.load_frames(tmp_path)
    assert [round(t, 1) for t, _ in got] == [0.1, 0.2, 0.3] and [p.name for _, p in got] == ["frame_000000.png", "frame_000001.png", "frame_000002.png"]


def test_the_streams_of_two_cameras_are_compared_by_their_last_frame():
    a = [(t, None) for t in (0.0, 10.0, 156.0)]
    b = [(t, None) for t in (0.0, 10.0, 146.0)]
    assert demo.stream_shortfall(a, b) == pytest.approx(10.0)
    assert demo.stream_shortfall(a, a) == 0.0
