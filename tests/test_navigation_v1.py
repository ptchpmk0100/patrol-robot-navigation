"""v1 industrial wheel controller: corridor stop and spin gating (ticket T13)."""

from types import SimpleNamespace

import numpy as np

from mobile_fusion.industrial.navigation import spin_is_clear, wheel_command


def _frame(points: list[tuple[float, float]] = (), rays: int = 128):
    """Robot-relative LiDAR with returns at the given (x ahead, y left) points."""
    angles = np.linspace(-np.pi, np.pi, rays, endpoint=False)
    ranges = np.full(rays, 3.5)
    for x, y in points:
        index = int(np.argmin(np.abs(np.angle(np.exp(1j * (angles - np.arctan2(y, x)))))))
        ranges[index] = min(ranges[index], float(np.hypot(x, y)))
    return SimpleNamespace(lidar_angles=angles, lidar_ranges=ranges)


POSE = np.array([0.0, 0.0, 0.0])
STRAIGHT = [np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([5.0, 0.0])]


def test_open_corridor_drives_forward():
    left, right = wheel_command(POSE, STRAIGHT, _frame())
    assert left > 0 and right > 0


def test_obstacle_at_the_front_corner_stops_the_robot():
    # About -30 degrees: outside the old +/-18 degree cone, inside the footprint corridor.
    assert wheel_command(POSE, STRAIGHT, _frame([(0.55, -0.32)])) == (0.0, 0.0)


def test_nearby_obstacle_slows_but_does_not_stop():
    left, right = wheel_command(POSE, STRAIGHT, _frame([(1.1, 0.5)]))
    assert 0 < (left + right) / 2 < 3.0


def test_no_in_place_spin_inside_the_corner_sweep():
    behind = [np.array([0.0, 0.0]), np.array([-5.0, 0.0])]
    frame = _frame([(0.0, 0.40)])
    assert not spin_is_clear(frame)
    assert wheel_command(POSE, behind, frame) == (0.0, 0.0)
    left, right = wheel_command(POSE, behind, _frame())
    assert left == -right and left != 0
