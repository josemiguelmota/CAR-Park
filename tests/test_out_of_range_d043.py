"""D-043: ``F > K`` is treated like ``F < 0`` (extension of D-027 b).

* the principal loss excludes both (the replay's ``out_of_range``) and the report counts them
  apart (``n_free_negative`` / ``n_free_above_capacity``);
* for P_free (spec: P(F >= 1)) the observed event is ``F >= 1``: ``F < 0`` is "no free slot" and
  ``F > K`` is "a free slot".
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from carpark.data.grid import GridStep
from carpark.data.reader import SectionMetadata
from carpark.eval.losses import mae_normalized_with_mask, observed_free_event, out_of_range_mask
from carpark.protocol import free_negative


def _step(t: datetime, free: int, total: int) -> GridStep:
    return GridStep(
        grid_utc=t, last_modified=t, fetched_utc=t, total=total, free=free, y=free / total,
        inferred=False, out_of_range=free < 0 or free > total, is_empty=False, n_obs=1,
    )


def test_report_counts_negative_and_above_capacity_apart() -> None:
    base = datetime(2026, 12, 16, 23, 0, tzinfo=UTC)  # 17 Dec 00:00 Madrid
    steps = [
        _step(base, 10, 355),
        _step(base + timedelta(minutes=5), 356, 355),
        _step(base + timedelta(minutes=10), 358, 355),
        _step(base + timedelta(minutes=15), -2, 355),
        _step(base + timedelta(minutes=20), 355, 355),  # F = K is in range
    ]
    md = {"g": SectionMetadata("g", "Mamelon", "parking", "[]", "parking")}
    value = free_negative.compute_group({"g": steps}, md)["value"]
    (row,) = value["as_is"]
    assert row["local_date"] == "2026-12-17"
    assert row["n_filled"] == 5
    assert row["n_free_negative"] == 1 and row["min_free"] == -2
    assert row["n_free_above_capacity"] == 2 and row["max_free_minus_capacity"] == 3
    assert row["n_out_of_range"] == 3
    (ex,) = value["excluded"]
    assert ex["n_filled_after_exclude"] == 2  # both kinds excluded (D-027 b + D-043)
    tot = value["totals_by_series"]["g"]
    assert tot == {
        "name": "Mamelon", "n_filled": 5, "n_free_negative": 1, "n_free_above_capacity": 2,
        "n_out_of_range": 3,
    }


def test_principal_loss_excludes_above_capacity_like_negative() -> None:
    y_true = np.array([356.0, -2.0, 100.0])
    k = np.array([355.0, 355.0, 355.0])
    assert out_of_range_mask(y_true, k).tolist() == [True, True, False]
    main, sens, n_excl = mae_normalized_with_mask(y_true, np.array([300.0, 0.0, 90.0]), k)
    assert n_excl == 2
    assert main == 10.0 / 355.0
    assert sens > main


def test_p_free_event_counts_above_capacity_as_free_and_negative_as_not() -> None:
    assert observed_free_event(356) is True  # F > K: "there is a free slot" (D-043)
    assert observed_free_event(-3) is False  # F < 0: "no free slot" (D-027)
    assert observed_free_event(0) is False
    assert observed_free_event(1) is True
    assert observed_free_event(None) is None
