"""Public scoring seam: paths and covariance are checked against supplied truth."""

import numpy as np

from mobile_fusion.benchmark import position_rmse


def test_position_rmse_uses_reference_trajectory():
    truth = np.array([[0., 0., 0.], [1., 0., 0.]])
    estimate = np.array([[0., 0., 0.], [0., 1., 0.]])
    assert position_rmse(truth, estimate) == 1.0
