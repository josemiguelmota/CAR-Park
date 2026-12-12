"""MAE and MSE normalised by K behave as expected and skip NaN / non-positive K."""

from __future__ import annotations

import math

import numpy as np

from carpark.eval.losses import mae_normalized, mse_normalized, per_step_absolute_error


def test_per_step_absolute_error_is_abs_over_k() -> None:
    errors = per_step_absolute_error([10.0, 20.0, 30.0], [8.0, 25.0, 30.0], [100.0, 100.0, 100.0])
    assert errors[0] == 0.02
    assert errors[1] == 0.05
    assert errors[2] == 0.0


def test_losses_skip_non_positive_k_and_nan() -> None:
    errors = per_step_absolute_error([5.0, 5.0], [10.0, 10.0], [0.0, 100.0])
    assert math.isnan(errors[0])
    assert errors[1] == 0.05


def test_mae_and_mse_against_analytic_values() -> None:
    y = np.array([10.0, 10.0, 10.0])
    yhat = np.array([5.0, 10.0, 15.0])
    k = np.array([100.0, 100.0, 100.0])
    # |err| / K = [0.05, 0, 0.05] -> MAE = 1/30
    assert math.isclose(mae_normalized(y, yhat, k), (0.05 + 0.0 + 0.05) / 3)
    # (err/K)^2 = [0.0025, 0, 0.0025] -> MSE = 0.005/3
    assert math.isclose(mse_normalized(y, yhat, k), (0.0025 + 0.0 + 0.0025) / 3)
