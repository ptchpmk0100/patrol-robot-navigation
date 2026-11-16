from types import SimpleNamespace

import numpy as np
import pytest

from mobile_fusion.industrial.control_v2 import (
    FOOTPRINT_RADIUS_M,
    LATTICE_SPEEDS,
    _rollout,
    rollout_command,
)


def _frame(wall_y: float | None = None, rays: int = 180):
    """Robot at the origin facing +x; optional infinite wall along y = wall_y > 0."""
    angles = np.linspace(-np.pi, np.pi, rays, endpoint=False)
    ranges = np.full(rays, 3.5)
    if wall_y is not None:
        facing = np.sin(angles) > 1e-6
        ranges[facing] = np.minimum(wall_y / np.sin(angles[facing]), 3.5)
    return SimpleNamespace(lidar_angles=angles, lidar_ranges=ranges)


def _is_spin_in_place(command) -> bool:
    left, right = command
    return abs(left + right) < 1e-9 and abs(left) > 0


def test_open_aisle_command_uses_the_cruise_speed():
    command = rollout_command(
        np.array([0.0, 0.0, 0.0]),
        np.array([[0.0, 0.0], [5.0, 0.0]]),
        _frame(),
        policy="risk",
    )

    assert np.mean(command) == pytest.approx(max(LATTICE_SPEEDS))


@pytest.mark.parametrize("policy", ["baseline", "risk"])
def test_inside_the_margin_the_controller_escapes_without_closing_in(policy):
    wall = 0.40  # inside both hard gates (0.45 and 0.53)
    pose = np.array([0.0, 0.0, 0.0])
    command = rollout_command(pose, np.array([[0.0, 0.0], [5.0, 0.0]]),
                              _frame(wall), policy=policy)

    assert command != (0.0, 0.0), "trapped: every command rejected next to a wall"
    trajectory = _rollout(pose, *command)
    distances = wall - trajectory[:, 1]
    assert distances.min() >= wall - 1e-3
    assert distances[-1] > wall


@pytest.mark.parametrize("policy", ["baseline", "risk"])
def test_no_in_place_spin_when_the_corners_would_sweep_an_obstacle(policy):
    wall = FOOTPRINT_RADIUS_M - 0.05
    command = rollout_command(np.array([0.0, 0.0, 0.0]),
                              np.array([[0.0, 0.0], [-5.0, 0.0]]),  # goal behind
                              _frame(wall), policy=policy)

    assert not _is_spin_in_place(command)


def test_in_place_spin_is_still_used_in_open_space():
    command = rollout_command(np.array([0.0, 0.0, 0.0]),
                              np.array([[0.0, 0.0], [-5.0, 0.0]]),
                              _frame(), policy="baseline")

    assert _is_spin_in_place(command)
