"""Ramp-safe projection of a ring-organised 3D cloud into a 2D scan."""
import math

import numpy as np
import pytest

from patrol_worlds import ground

SENSOR_HEIGHT = 0.51
ELEVATIONS = np.radians(np.linspace(-15.0, 15.0, 16))


def _cast(surface, azimuth=0.0, pitch=0.0):
    """Ray-march one azimuth of the 16 rings over ``surface(x) -> height``; misses are inf."""
    column = []
    for elevation in ELEVATIONS:
        angle = elevation + pitch
        point = [np.inf] * 3
        for r in np.arange(0.2, 20.0, 0.01):
            x, z = r * math.cos(angle), SENSOR_HEIGHT + r * math.sin(angle)
            if z <= surface(x):
                # back into the (possibly pitched) sensor frame
                point = [r * math.cos(elevation) * math.cos(azimuth), r * math.cos(elevation) * math.sin(azimuth),
                         r * math.sin(elevation)]
                break
        column.append(point)
    return np.array(column)[:, None, :]          # (rings, azimuths, xyz)


def _range(cloud):
    return ground.obstacle_ranges(cloud, SENSOR_HEIGHT)[0]


def test_flat_ground_is_not_an_obstacle():
    assert _range(_cast(lambda x: 0.0)) == math.inf


def test_a_1_in_12_ramp_ahead_is_not_an_obstacle():
    assert _range(_cast(lambda x: min(max(0.0, (x - 2.0) / 12.0), 0.5))) == math.inf


def test_the_far_end_of_a_ramp_seen_from_on_it_is_not_an_obstacle():
    # sensor pitched up by the ramp angle: flat ground ahead looks like it falls away
    slope = math.atan(1.0 / 12.0)
    assert _range(_cast(lambda x: min(x / 12.0, 0.25), pitch=slope)) == math.inf


@pytest.mark.parametrize("surface, distance", [
    (lambda x: 3.0 if x >= 4.0 else 0.0, 4.0),            # wall
    (lambda x: 0.5 if x >= 3.0 else 0.0, 3.0),            # the side of the ramp, a 0.5 m step
])
def test_walls_and_steps_are_obstacles(surface, distance):
    assert _range(_cast(surface)) == pytest.approx(distance, abs=0.1)


def test_the_nearest_obstacle_wins_and_missing_returns_are_ignored():
    cloud = _cast(lambda x: 3.0 if x >= 5.0 else 0.0)
    cloud[3] = np.nan
    assert _range(cloud) == pytest.approx(5.0, abs=0.1)


def test_a_raised_return_with_nothing_under_it_is_not_taken_for_ground():
    # An overhang 0.4 m up, 1.9 m out, with no ground return before it: the slope allowance must not
    # keep growing with distance, or this would count as a ramp.
    cloud = np.full((16, 1, 3), np.inf)
    cloud[0, 0] = [1.9, 0.0, 0.4 - SENSOR_HEIGHT]
    assert _range(cloud) == pytest.approx(1.9)


def _face(distance, height):
    """Exact, noise-free returns from flat ground with a vertical face ``distance`` ahead."""
    column = []
    for elevation in ELEVATIONS:
        ground_r = SENSOR_HEIGHT / math.tan(-elevation) if elevation < 0 else math.inf
        r = min(ground_r, distance)
        z = r * math.tan(elevation)
        visible = r < math.inf and z + SENSOR_HEIGHT <= height + 1e-9
        column.append([r, 0.0, z] if visible else [np.inf] * 3)
    return np.array(column)[:, None, :]


@pytest.mark.parametrize("distance", [1.0, 1.1, 1.2, 1.3, 1.4])
@pytest.mark.parametrize("height", [1.5, 1.7, 3.0])
def test_a_close_vertical_face_is_not_climbed_as_if_it_were_ground(distance, height):
    # Neighbouring rings land a few centimetres apart on a near face, each within the step tolerance.
    assert _range(_face(distance, height)) == pytest.approx(distance, abs=0.02)
