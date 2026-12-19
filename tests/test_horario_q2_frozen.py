"""Review 2026-12-19 M-2: the list of series with q2 = 0 is frozen and its border declared.

``horario_actividad`` emits ``q2_zero_series_frozen``: the main-analysis series whose q2 is not
identifiable, each with its ``max_p_change``, the hour, the count of pairs and changes there, the
binomial standard error sqrt(p (1 - p) / n) and whether it is BORDERLINE (|p - 0.32| < one
standard error); also the borderline series on the identifiable side. The threshold does not
move; the list is not recomputed with later data, and the sensitivity q2_active_quiet_8h covers
the other classification of a borderline series.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.protocol import horario_actividad as ha

_MADRID = ZoneInfo("Europe/Madrid")
_START = datetime(2026, 12, 7, 0, 0, tzinfo=_MADRID).astimezone(UTC)
_DAYS = 13  # 13 days x 12 pairs = 156 pairs at each hour, as Estacion de Tren on 19 Dec


def _step(t: datetime, free: int) -> GridStep:
    return GridStep(
        grid_utc=t, last_modified=t, fetched_utc=t, total=10, free=free, y=free / 10,
        inferred=False, out_of_range=False, is_empty=False, n_obs=1,
    )


def _with_changes_at_18(n_changes: int, *, background_every: int = 0) -> list[GridStep]:
    """``n_changes`` changes among the 156 pairs of local hour 18; optionally one change every
    ``background_every`` steps in 9-17 local (below the hour-18 rate)."""
    steps: list[GridStep] = []
    free, seen18 = 5, 0
    for i in range(_DAYS * 288):
        t = _START + i * GRID_STEP
        hour = t.astimezone(_MADRID).hour
        change = False
        if i > 0 and hour == 18:
            change = seen18 < n_changes
            seen18 += 1
        elif i > 0 and background_every and 9 <= hour < 18 and i % background_every == 0:
            change = True
        if change:
            free = 6 if free == 5 else 5
        steps.append(_step(t, free))
    return steps


def _payload(**series: list[GridStep]) -> dict:  # type: ignore[type-arg]
    return ha.compute_group(dict(series), {g: g.upper() for g in series})


def test_estacion_like_series_is_q2_zero_and_borderline() -> None:
    block = _payload(near=_with_changes_at_18(47))["q2_zero_series_frozen"]
    (row,) = block["series"]
    p = 47 / 156
    assert row["section_guid"] == "near" and row["name"] == "NEAR"
    assert row["max_p_change"] == pytest.approx(p)
    assert row["max_p_change_hour_local"] == 18
    assert (row["n_changes_at_hour"], row["n_pairs_at_hour"]) == (47, 156)
    assert row["standard_error"] == pytest.approx(math.sqrt(p * (1 - p) / 156))
    assert row["distance_to_threshold"] == pytest.approx(ha.DETECTABILITY_P_CHANGE - p)
    assert row["borderline"] is True
    assert row["n_changes_to_cross"] == 50  # 50/156 = 0.3205 > 0.32
    assert block["borderline_series"] == ["near"]
    assert block["threshold"] == ha.DETECTABILITY_P_CHANGE  # the threshold does not move


def test_far_series_is_q2_zero_and_not_borderline() -> None:
    block = _payload(far=_with_changes_at_18(16))["q2_zero_series_frozen"]
    (row,) = block["series"]
    assert row["borderline"] is False and block["borderline_series"] == []


def test_identifiable_series_close_to_the_threshold_is_listed_as_borderline() -> None:
    payload = _payload(above=_with_changes_at_18(52), busy=_with_changes_at_18(156))
    block = payload["q2_zero_series_frozen"]
    assert block["series"] == []  # both identifiable
    assert block["borderline_series"] == ["above"]
    (b,) = block["borderline_identifiable"]
    assert b["section_guid"] == "above" and b["q2_identifiable"] is True
    assert b["max_changes_not_detectable"] == 49  # 49/156 = 0.314 <= 0.32


def test_only_main_analysis_series_and_the_freeze_is_declared() -> None:
    near, far = _with_changes_at_18(47), _with_changes_at_18(16)
    payload = ha.compute_group({"near": near, "far": far}, include_guids={"near"})
    block = payload["q2_zero_series_frozen"]
    assert [r["section_guid"] for r in block["series"]] == ["near"]
    assert block["section_guids"] == ["near"]
    assert "not recomputed" in block["freeze_rule"]
    for word in ("live", "protocol B", "LOLO", "LOTO"):
        assert word in block["freeze_rule"]
    assert "q2_active_quiet_8h" in block["borderline_sensitivity"]
    assert "one standard error" in block["borderline_rule"]
