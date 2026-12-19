"""D-037 5: the 19 predictive quantiles 0.05...0.95 of the spec from a model's native quantiles.

* levels already native (Chronos-2): the native subset, unchanged (identity);
* intermediate levels (TimesFM, Bolt: 0.15...0.85): linear interpolation in probability between the
  adjacent native levels;
* 0.05 / 0.95 when not native: the model's median plus the empirical 0.05 / 0.95 quantiles of its
  own recent residuals (the spec's mechanism for non-native models), monotonicity forced;
* everything clipped to [0, K]; the output is always non-decreasing.
"""

from __future__ import annotations

import itertools
import random

import pytest

from carpark.models.quantiles import SPEC_QUANTILE_LEVELS, complete_quantiles

_DECILES = tuple(round(0.1 * i, 1) for i in range(1, 10))
_CHRONOS2 = (0.01, *SPEC_QUANTILE_LEVELS, 0.99)


def test_spec_levels_are_the_19_from_0_05_to_0_95() -> None:
    assert len(SPEC_QUANTILE_LEVELS) == 19
    assert SPEC_QUANTILE_LEVELS[0] == 0.05 and SPEC_QUANTILE_LEVELS[-1] == 0.95
    assert all(
        b - a == pytest.approx(0.05)
        for a, b in itertools.pairwise(SPEC_QUANTILE_LEVELS)
    )


def test_identity_when_the_levels_are_native() -> None:
    values = [float(i) for i in range(len(_CHRONOS2))]  # 0..20, monotone, inside [0, K]
    out = complete_quantiles(_CHRONOS2, values, residuals=(), median=10.0, capacity=40)
    assert out == tuple(values[1:-1])


def test_intermediate_levels_interpolate_linearly_in_probability() -> None:
    values = [10.0 * i for i in range(1, 10)]  # q0.1 = 10, ..., q0.9 = 90
    out = dict(zip(SPEC_QUANTILE_LEVELS, complete_quantiles(
        _DECILES, values, residuals=[-1.0, 0.0, 1.0], median=50.0, capacity=200,
    ), strict=True))
    assert out[0.1] == 10.0 and out[0.5] == 50.0 and out[0.9] == 90.0
    assert out[0.15] == pytest.approx(15.0)
    assert out[0.85] == pytest.approx(85.0)
    assert out[0.35] == pytest.approx(35.0)


def test_tails_use_the_median_plus_residual_quantiles() -> None:
    values = [10.0 * i for i in range(1, 10)]
    residuals = [float(r) for r in range(-50, 51)]  # empirical q0.05 = -45, q0.95 = 45
    out = complete_quantiles(_DECILES, values, residuals=residuals, median=50.0, capacity=200)
    assert out[0] == pytest.approx(5.0)  # 50 - 45 <= q0.10 = 10
    assert out[-1] == pytest.approx(95.0)  # 50 + 45 >= q0.90 = 90


def test_tails_are_forced_monotone() -> None:
    values = [10.0 * i for i in range(1, 10)]
    out = complete_quantiles(_DECILES, values, residuals=[0.0] * 5, median=50.0, capacity=200)
    assert out[0] == 10.0  # 50 + 0 > q0.10: forced down to q0.10
    assert out[-1] == 90.0  # 50 + 0 < q0.90: forced up to q0.90


def test_tails_without_residuals_are_degenerate_not_refused() -> None:
    # D-038 4: never raise; without residuals q0.05 = q0.10 and q0.95 = q0.90.
    out = complete_quantiles(_DECILES, list(range(1, 10)), residuals=(), median=5.0, capacity=20)
    assert out[0] == out[1] == 1.0
    assert out[-1] == out[-2] == 9.0


def test_uncovered_intermediate_level_is_refused() -> None:
    with pytest.raises(ValueError, match="cover"):
        complete_quantiles((0.2, 0.5, 0.8), [1.0, 2.0, 3.0], residuals=[0.0], median=2.0,
                           capacity=10)


def test_mismatched_inputs_are_refused() -> None:
    with pytest.raises(ValueError):
        complete_quantiles(_DECILES, [1.0, 2.0], residuals=[0.0], median=1.0, capacity=10)
    with pytest.raises(ValueError):
        complete_quantiles(_DECILES, list(range(9)), residuals=[0.0], median=1.0, capacity=0)


@pytest.mark.parametrize("seed", range(200))
def test_property_monotone_and_within_capacity(seed: int) -> None:
    rng = random.Random(seed)
    capacity = rng.choice([2, 5, 40, 300])
    native = _DECILES if rng.random() < 0.6 else _CHRONOS2
    # Native values may cross and leave [0, K] (raw model output in slots).
    values = [rng.uniform(-0.3 * capacity, 1.3 * capacity) for _ in native]
    if rng.random() < 0.5:
        values.sort()
    residuals = [rng.gauss(0.0, 0.2 * capacity) for _ in range(rng.randint(1, 60))]
    median = rng.uniform(-0.2 * capacity, 1.2 * capacity)
    out = complete_quantiles(native, values, residuals=residuals, median=median,
                             capacity=capacity)
    assert len(out) == 19
    assert all(0.0 <= v <= capacity for v in out)
    assert all(a <= b for a, b in itertools.pairwise(out))


@pytest.mark.parametrize("seed", range(50))
def test_property_identity_on_monotone_native_values_inside_capacity(seed: int) -> None:
    rng = random.Random(1000 + seed)
    capacity = rng.choice([3, 50, 400])
    values = sorted(rng.uniform(0, capacity) for _ in _CHRONOS2)
    out = complete_quantiles(_CHRONOS2, values, residuals=(), median=values[10],
                             capacity=capacity)
    assert out == tuple(values[1:-1])
