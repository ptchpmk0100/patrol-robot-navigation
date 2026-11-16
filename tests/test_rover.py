"""The first public seam: commanded wheels versus MuJoCo pose."""

import numpy as np

from mobile_fusion.world import Rover


def test_wheel_commands_move_rover_in_mujoco():
    rover = Rover()
    start = rover.data.qpos[:3].copy()
    rover.drive(left=2.0, right=2.0, seconds=2.0)
    actual = rover.data.qpos[:3] - start
    assert actual[0] > 0.15
    assert abs(actual[1]) < 0.02


def test_opposed_wheels_turn_rover_in_mujoco():
    rover = Rover()
    rover.drive(left=-2.0, right=2.0, seconds=2.0)
    assert abs(rover.data.qpos[2]) > 0.3


def test_same_command_sequence_replays_exactly():
    paths = []
    for _ in range(2):
        rover = Rover()
        rover.drive(left=2.0, right=2.0, seconds=1.0)
        rover.drive(left=-2.0, right=2.0, seconds=1.0)
        paths.append(rover.data.qpos.copy())
    np.testing.assert_array_equal(*paths)
