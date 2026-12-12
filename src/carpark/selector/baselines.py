"""Selector baselines (spec §"Experimento decisivo, ablaciones y criterios de éxito").

B8 (EWA / Fixed Share) is the online learning baseline that updates expert weights from recent
losses: :class:`EWAFixedShare` implements the Herbster-Warmuth Fixed Share with the plain EWA as
``alpha=0`` special case.

B8 uses the losses produced by :mod:`carpark.eval.replay` (same normalisation, same contract) and
trivial experts (persistence, moving mean). The experts live in :mod:`carpark.selector.experts` and
are kept minimal here: this module scaffolds the online update, not the whole suite of models that
will come in prompt 2.x.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

_FArr = NDArray[np.float64]
_InArr = Sequence[float] | NDArray[Any]

__all__ = ["EWAFixedShare", "MeanExpert", "PersistenceExpert"]


@dataclass
class EWAFixedShare:
    """EWA with Fixed Share (Herbster-Warmuth, spec B8).

    At each step, given per-expert losses ``l_i``, the weights are updated as

      w_i  <-  w_i * exp(-eta * l_i)                 (EWA)
      w_i  <-  (1 - alpha) * w_i + alpha * mean(w)   (Fixed Share mixing)

    and finally re-normalised. With ``alpha = 0`` this is plain EWA. Losses are expected to be
    comparable and non-negative; feed MAE normalised by K (``carpark.eval.losses.mae_normalized``).
    """

    eta: float
    alpha: float
    n_experts: int
    weights: _FArr = field(init=False)

    def __post_init__(self) -> None:
        if self.eta <= 0:
            raise ValueError("eta must be positive")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1]")
        if self.n_experts < 2:
            raise ValueError("Fixed Share needs at least 2 experts")
        self.weights = np.full(self.n_experts, 1.0 / self.n_experts, dtype=float)

    def update(self, losses: _InArr) -> _FArr:
        """Apply one EWA step followed by the Fixed Share mixing; return the new weights."""
        arr = np.asarray(losses, dtype=float)
        if arr.shape != (self.n_experts,):
            raise ValueError(f"losses must have shape ({self.n_experts},), got {arr.shape}")
        if np.any(np.isnan(arr)):
            raise ValueError("losses must be finite; got NaN")
        # EWA step with a shift for numerical stability (subtracting a constant does not change
        # the ratios after renormalisation).
        shifted = -self.eta * (arr - float(np.min(arr)))
        w = self.weights * np.exp(shifted)
        total = float(w.sum())
        if total <= 0.0 or not np.isfinite(total):
            w = np.full(self.n_experts, 1.0 / self.n_experts, dtype=float)
        else:
            w = w / total
        # Fixed Share mixing: pull a fraction alpha toward the uniform distribution.
        uniform = np.full(self.n_experts, 1.0 / self.n_experts, dtype=float)
        w = (1.0 - self.alpha) * w + self.alpha * uniform
        w = w / float(w.sum())
        self.weights = w
        return self.weights.copy()

    def predict(self, expert_values: _InArr) -> float:
        """Return the weighted average of the experts' point predictions."""
        arr = np.asarray(expert_values, dtype=float)
        if arr.shape != (self.n_experts,):
            raise ValueError(f"expert_values must have shape ({self.n_experts},), got {arr.shape}")
        return float((self.weights * arr).sum())


# -- Trivial experts for B8 scaffolding (richer models land in prompt 2.x) ---------------
@dataclass(frozen=True)
class PersistenceExpert:
    """Constant-persistence expert: predict the last observed value for every horizon."""

    name: str = "persistence"

    def predict(self, last_value: float) -> float:
        return float(last_value)


@dataclass(frozen=True)
class MeanExpert:
    """Moving-mean expert over a fixed history length."""

    window: int
    name: str = "mean"

    def __post_init__(self) -> None:
        if self.window < 1:
            raise ValueError("window must be >= 1")

    def predict(self, history: _InArr) -> float:
        arr = np.asarray(history, dtype=float)
        if arr.size == 0:
            raise ValueError("history is empty")
        tail = arr[-self.window :]
        return float(np.nanmean(tail))
