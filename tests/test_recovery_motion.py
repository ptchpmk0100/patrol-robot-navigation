import math

import numpy as np

from patrol_safety.recovery_motion import recovery_velocity


def test_clear_surroundings_turn_during_spin_phase():
    assert recovery_velocity(0.0, [2.0], [0.0]) == (0.0, 0.6, 0)


def test_clear_surroundings_drive_forward_when_front_is_free():
    assert recovery_velocity(13.0, [2.0], [0.0]) == (0.25, 0.0, 0)


def test_clear_surroundings_stop_when_front_is_not_free():
    assert recovery_velocity(13.0, [1.0], [0.0]) == (0.0, 0.0, 0)


def test_clear_surroundings_stop_during_rest_phase():
    assert recovery_velocity(17.0, [2.0], [0.0]) == (0.0, 0.0, 0)


def test_side_wall_at_turning_clearance_turns_in_place():
    ranges = [0.65, 2.0, 1.0]
    angles = [math.pi / 2, 0.0, math.pi]
    assert recovery_velocity(0.0, ranges, angles) == (0.0, 0.6, 0)


def test_left_wall_below_turning_clearance_drives_forward_and_turns_right():
    ranges = [0.60, 2.0, 1.0]
    angles = [math.pi / 2, 0.0, math.pi]
    assert recovery_velocity(0.0, ranges, angles) == (0.15, -0.1, 1)


def test_right_wall_drives_forward_and_turns_left():
    ranges = [0.55, 2.0, 1.0]
    angles = [-math.pi / 2, 0.0, math.pi]
    assert recovery_velocity(0.0, ranges, angles) == (0.15, 0.1, 1)


def test_front_closer_than_rear_reverses_away_from_wall():
    ranges = [0.55, 0.6, 1.0]
    angles = [math.pi / 2, 0.0, math.pi]
    assert recovery_velocity(0.0, ranges, angles) == (-0.15, 0.1, -1)


def test_alternating_front_and_rear_minima_keep_previous_direction():
    angles = [math.pi / 2, 0.0, math.pi]
    direction = 1
    for ranges in ([0.55, 0.90, 0.95], [0.55, 0.95, 0.90]) * 4:
        v, w, direction = recovery_velocity(0.0, ranges, angles, direction=direction)
        assert (v, w, direction) == (0.15, -0.1, 1)


def test_direction_flips_only_for_blocked_driven_sector_with_margin():
    angles = [math.pi / 2, 0.0, math.pi]
    assert recovery_velocity(0.0, [0.50, 0.59, 0.70], angles, direction=1) == (-0.15, 0.1, -1)
    assert recovery_velocity(0.0, [0.50, 0.59, 0.69], angles, direction=1) == (0.15, -0.1, 1)
    assert recovery_velocity(0.0, [0.50, 0.60, 0.80], angles, direction=1) == (0.15, -0.1, 1)


def test_both_ends_blocked_turns_in_place():
    ranges = [0.55, 0.58, 0.59]
    angles = [math.pi / 2, 0.0, math.pi]
    assert recovery_velocity(0.0, ranges, angles, direction=1) == (0.0, 0.6, 0)


def test_restored_clearance_clears_escape_direction():
    ranges = [0.65, 2.0, 1.0]
    angles = [math.pi / 2, 0.0, math.pi]
    assert recovery_velocity(0.0, ranges, angles, direction=-1) == (0.0, 0.6, 0)


def test_non_default_spin_rate_is_used_for_each_in_place_turn():
    spin_rate = 0.37
    assert recovery_velocity(0.0, [2.0], [0.0], spin_rate=spin_rate) == (0.0, spin_rate, 0)
    assert recovery_velocity(
        0.0,
        [0.55, 0.58, 0.59],
        [math.pi / 2, 0.0, math.pi],
        spin_rate=spin_rate,
    ) == (0.0, spin_rate, 0)


def test_non_finite_and_non_positive_ranges_are_ignored():
    ranges = [math.nan, math.inf, 0.0, -1.0, 2.0]
    angles = [math.pi / 2, -math.pi / 2, 0.0, math.pi, 0.0]
    assert recovery_velocity(0.0, ranges, angles) == (0.0, 0.6, 0)


def test_wall_recovery_clears_turning_radius_without_footprint_contact():
    wall_y = 0.55
    x = y = heading = 0.0
    dt = 0.1
    minimum_clearance = math.inf
    reached_turning_clearance = False
    direction = 0

    for step in range(200):
        wall_x = np.linspace(x - 10.0, x + 10.0, 2001)
        dx = wall_x - x
        dy = np.full_like(dx, wall_y - y)
        base_x = dx * math.cos(heading) + dy * math.sin(heading)
        base_y = -dx * math.sin(heading) + dy * math.cos(heading)
        ranges = np.hypot(base_x, base_y)
        angles = np.arctan2(base_y, base_x)

        v, w, direction = recovery_velocity(step * dt, ranges, angles, direction=direction)
        if w:
            next_heading = heading + w * dt
            x += v / w * (math.sin(next_heading) - math.sin(heading))
            y -= v / w * (math.cos(next_heading) - math.cos(heading))
            heading = next_heading
        else:
            x += v * math.cos(heading) * dt
            y += v * math.sin(heading) * dt

        centre_distance = wall_y - y
        footprint_extent = 0.5 * abs(math.sin(heading)) + 0.39 * abs(math.cos(heading))
        minimum_clearance = min(minimum_clearance, centre_distance - footprint_extent)
        reached_turning_clearance |= centre_distance >= 0.634

    assert reached_turning_clearance
    assert minimum_clearance > 0.0
