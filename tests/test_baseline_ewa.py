"""EWA / Fixed Share baseline (B8): weights collapse onto the best expert; alpha floor holds."""

from __future__ import annotations

import math

import pytest

from carpark.selector.baselines import EWAFixedShare, MeanExpert, PersistenceExpert


def test_weights_concentrate_on_the_best_expert_under_constant_favorable_losses() -> None:
    ewa = EWAFixedShare(eta=1.0, alpha=0.0, n_experts=3)
    # Expert 0 always has loss 0; the rest always lose 1.
    for _ in range(50):
        ewa.update([0.0, 1.0, 1.0])
    # Expert 0 should be nearly all the weight.
    assert ewa.weights[0] > 0.999
    assert ewa.weights[1] < 1e-3
    assert ewa.weights[2] < 1e-3


def test_alpha_floor_keeps_every_expert_above_alpha_over_n() -> None:
    ewa = EWAFixedShare(eta=10.0, alpha=0.3, n_experts=2)
    for _ in range(200):
        ewa.update([0.0, 100.0])  # strongly punish expert 1
    # With alpha=0.3 and n=2 the Fixed Share mixing keeps a lower bound of alpha / n = 0.15.
    assert ewa.weights[1] >= 0.3 / 2 - 1e-9
    assert math.isclose(ewa.weights.sum(), 1.0, rel_tol=1e-9, abs_tol=1e-12)


def test_initial_weights_are_uniform_and_sum_to_one() -> None:
    ewa = EWAFixedShare(eta=0.5, alpha=0.1, n_experts=4)
    assert all(w == 0.25 for w in ewa.weights)


def test_bad_arguments_raise() -> None:
    with pytest.raises(ValueError):
        EWAFixedShare(eta=0.0, alpha=0.1, n_experts=3)
    with pytest.raises(ValueError):
        EWAFixedShare(eta=1.0, alpha=-0.1, n_experts=3)
    with pytest.raises(ValueError):
        EWAFixedShare(eta=1.0, alpha=0.1, n_experts=1)
    ewa = EWAFixedShare(eta=1.0, alpha=0.1, n_experts=2)
    with pytest.raises(ValueError):
        ewa.update([0.0])  # wrong shape
    with pytest.raises(ValueError):
        ewa.update([float("nan"), 0.0])


def test_persistence_and_mean_experts() -> None:
    assert PersistenceExpert().predict(42.0) == 42.0
    me = MeanExpert(window=3)
    assert me.predict([1.0, 2.0, 3.0, 4.0]) == 3.0  # mean of last 3
    with pytest.raises(ValueError):
        MeanExpert(window=0)
    with pytest.raises(ValueError):
        MeanExpert(window=2).predict([])
