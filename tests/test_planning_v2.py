import numpy as np

from mobile_fusion.industrial.planning_v2 import plan


def test_metric_footprint_fits_a_physically_wide_grid_corridor():
    occupied = np.zeros((18, 30), dtype=bool)
    occupied[5, :] = True
    occupied[11, :] = True
    path = plan(
        costmap=occupied,
        origin=np.array([0.0, 0.0]),
        resolution=0.20,
        start=np.array([1.0, 1.7]),
        goal=np.array([5.0, 1.7]),
        covariance=np.eye(2) * 0.05,
        footprint_radius=0.43,
        policy="baseline",
    )

    assert np.array_equal(path[0], np.array([1.0, 1.7]))
    assert np.array_equal(path[-1], np.array([5.0, 1.7]))
