"""Ticket 18 replay pieces on synthetic data (no downloaded log needed)."""

import math

import numpy as np

from mobile_fusion import radish


def _room_scan(pose: np.ndarray, beams: int = 180) -> np.ndarray:
    """Ranges from a laser at `pose` inside a 6 m x 4 m box room."""
    angles = pose[2] + radish._angles(beams)
    ranges = np.empty(beams)
    for index, angle in enumerate(angles):
        c, s = math.cos(angle), math.sin(angle)
        hits = []
        for wall, (axis, value) in enumerate(((0, -3.0), (0, 3.0), (1, -2.0), (1, 2.0))):
            direction = c if axis == 0 else s
            if abs(direction) > 1e-9:
                distance = (value - pose[axis]) / direction
                if distance > 0:
                    hits.append(distance)
        ranges[index] = min(hits)
    return ranges


def test_icp_recovers_a_pose_offset_that_odometry_got_wrong():
    true_pose = np.array([0.4, -0.3, 0.12])
    reference = radish._to_world(np.zeros(3), radish._points(
        _room_scan(np.zeros(3)), radish._angles(180)))
    current = radish._points(_room_scan(true_pose), radish._angles(180))
    biased_guess = true_pose + np.array([0.08, -0.06, 0.05])

    pose, accepted = radish._icp(reference, current, biased_guess)

    assert accepted
    assert np.linalg.norm(pose[:2] - true_pose[:2]) < 0.03
    assert abs(pose[2] - true_pose[2]) < 0.01


def test_flaser_lines_are_parsed_and_other_records_ignored(tmp_path):
    log = tmp_path / "tiny.carmen"
    readings = " ".join(["1.50"] * 180)
    log.write_text(
        "# comment\nODOM 0 0 0 0 0 0 1.0 host 1.0\n"
        f"FLASER 180 {readings} 1.0 2.0 0.5 1.0 2.0 0.5 2.0 host 2.0\n")

    ranges, poses = radish.read_flaser(log)

    assert ranges.shape == (1, 180)
    np.testing.assert_allclose(poses[0], [1.0, 2.0, 0.5])
