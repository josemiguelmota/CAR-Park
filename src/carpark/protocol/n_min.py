"""Protocol value: minimum losses ``n_min`` before a model has R (spec §"Arranque en frío").

Default = 36 (3 hours at 5-min cadence; spec proposal). The function also reports whether the curve
"average naive loss" vs ``n_min`` is monotonically decreasing in a short grid around 36 (12..48);
if so, the proposed value is kept. If not, the orchestrator still records 36 (the proposal) and
flags the curve so the author can review it.
"""

from __future__ import annotations

import itertools
from typing import Any

from carpark.data.grid import GridStep

__all__ = ["compute_group", "mean_losses_of_persistence"]

DEFAULT_N_MIN = 36


def mean_losses_of_persistence(steps: list[GridStep], *, horizon_steps: int) -> list[float]:
    """Per-step |y_{t+h} - y_t| / 1 for the persistence predictor (normalised like a MAE).

    D-031 (1), same rule as the replay (D-027 b): a pair is dropped only when its TARGET step is
    ``out_of_range`` (F<0, F>K or K<=0). An out-of-range INPUT with a valid target is scored: the
    persistence forecast is the degraded value itself, and degraded inputs are part of the problem
    under study (spec "Arranque en frío"). Empty steps, or an input with no defined ``y`` (K<=0),
    give no forecast and no pair.
    """
    out: list[float] = []
    for i in range(len(steps) - horizon_steps):
        a = steps[i]
        b = steps[i + horizon_steps]
        if a.is_empty or b.is_empty or a.y is None or b.y is None:
            continue
        if b.out_of_range:
            continue  # target outside [0, K]: excluded from the loss (D-027 b, D-031 1)
        out.append(abs(b.y - a.y))
    return out


def _is_monotone_non_increasing(values: list[float]) -> bool:
    return all(b <= a + 1e-9 for a, b in itertools.pairwise(values))


def compute_group(
    steps_by_guid: dict[str, list[GridStep]],
    *,
    grid: tuple[int, ...] = tuple(range(12, 49, 6)),
    horizon_steps: int = 12,  # 60 minutes at 5-min grid
    provisional: bool = True,
    include_guids: set[str] | None = None,
) -> dict[str, Any]:
    """Return the ``n_min`` value and the small grid used to check its monotonic property.

    ``include_guids`` (B-1): if provided, only these GUIDs feed the pooled monotone-check curve.
    Series excluded from the main analysis (``validez_series.exclusion_reasons``: D-026,
    D-032 10) must be absent from the set.
    """
    losses_by_section: dict[str, list[float]] = {
        g: mean_losses_of_persistence(s, horizon_steps=horizon_steps)
        for g, s in steps_by_guid.items()
        if include_guids is None or g in include_guids
    }
    rolling = []
    for n in grid:
        pooled: list[float] = []
        for arr in losses_by_section.values():
            if len(arr) >= n:
                pooled.extend(arr[n:])  # losses only after accumulating n
        rolling.append(sum(pooled) / len(pooled) if pooled else float("nan"))
    monotone = _is_monotone_non_increasing([v for v in rolling if v == v])
    value = DEFAULT_N_MIN
    return {
        "value": value,
        "justification": (
            f"n_min kept at proposal {DEFAULT_N_MIN} (~3 h at 5-min cadence). Monotonic sanity "
            f"check over n in {list(grid)}: {'passed' if monotone else 'inconclusive'}. "
            "Persistence pairs are dropped only when the target step is out_of_range "
            "(F<0, F>K or K<=0; D-027 b, D-031); out-of-range inputs with a valid target count."
        ),
        "components": {
            "grid": list(grid),
            "mean_horizon_loss_vs_n": rolling,
            "monotone_non_increasing": monotone,
        },
        "data_range": None,
        "manifest_ref": "manifest.json",
        "provisional": provisional,
    }
