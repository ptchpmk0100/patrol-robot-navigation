"""Ramp-safe projection: a ring-organised 3D cloud to one obstacle range per azimuth.

Along each azimuth the rings are walked outwards from the ground under the
sensor. A return continues the ground if it is no steeper than ``MAX_SLOPE``
from the last ground return, so a ramp (and the tilt of a robot driving onto
one) stays ground, while a wall or a step does not. Limit: something lower
than about 0.26 m can pass as ground.
"""
import math

import numpy as np

MAX_SLOPE = math.tan(math.radians(12.0))     # the campus ramp is 1:12 (4.8 degrees)
STEP_TOLERANCE_M = 0.05                      # height noise allowed between neighbouring ground returns
MIN_GROUND_ADVANCE_M = 0.1                   # the ground reference only moves outwards, never up a face in place
MAX_SLOPE_RUN_M = 1.0                        # the slope allowance stops growing here, so about 0.26 m at most
MAX_OBSTACLE_HEIGHT_M = 1.5                  # above the local ground; higher returns cannot touch the robot
MIN_RANGE_M = 0.25


def obstacle_ranges(cloud, sensor_height):
    """``cloud`` is (rings, azimuths, xyz) in the sensor frame, lowest ring first.

    Returns the horizontal range of the nearest obstacle return per azimuth, ``inf`` where there is none.
    """
    cloud = np.asarray(cloud, dtype=float)
    distance = np.hypot(cloud[..., 0], cloud[..., 1])
    height = cloud[..., 2]
    finite = np.isfinite(distance) & np.isfinite(height) & (distance >= MIN_RANGE_M)
    ranges = np.full(cloud.shape[1], np.inf)
    for column in range(cloud.shape[1]):
        ground_r, ground_z = 0.0, -sensor_height
        order = np.argsort(np.where(finite[:, column], distance[:, column], np.inf))
        for ring in order:
            if not finite[ring, column]:
                break
            r, z = distance[ring, column], height[ring, column]
            if abs(z - ground_z) <= STEP_TOLERANCE_M + MAX_SLOPE * min(MAX_SLOPE_RUN_M, max(0.0, r - ground_r)):
                if r - ground_r >= MIN_GROUND_ADVANCE_M:
                    ground_r, ground_z = r, z
            elif ground_z < z <= ground_z + MAX_OBSTACLE_HEIGHT_M:   # above: obstacle; below: a drop, ignored
                ranges[column] = r
                break
    return ranges
