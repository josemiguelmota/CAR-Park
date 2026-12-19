"""D-037 2 and the minors m-1, m-2, m-3, m-8 of the D-036 review in ``horario_actividad``.

* D-037 2: a series whose detectability window is ``null`` (no hour with P(change in 5 min) >
  0.32) has q2 not identifiable: ``q2_identifiable: false`` and ``q2_main_analysis: "zero"`` (q2 = 0
  in D); the sensitivity ``q2_active_quiet_8h`` keeps the quiet_8h window there. The output carries,
  per car-park type, the fraction of active steps with q2 >= 1/6, >= 1/2 and = 1, with quiet_8h in
  every series and with the rule applied.
* m-1: tied quiet-block starts are emitted; the tie rule (smallest start) is kept and declared
  arbitrary.
* m-2: hours with few contiguous pairs (on fewer than half of the days) are emitted.
* m-3: 0.32 is declared as the rounding of 1 - 0.01^(1/12), with its effect per series.
* m-8: the 08-22 rule of ``validez_series`` is declared as a validity rule, not the q2 window.
"""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.protocol import horario_actividad as ha
from carpark.quality.detectors import q2_active_mask, q2_frozen_series

_MADRID = ZoneInfo("Europe/Madrid")
_K = 100
_START = datetime(2026, 12, 7, 0, 0, tzinfo=_MADRID).astimezone(UTC)


def _step(t: datetime, free: int | None) -> GridStep:
    empty = free is None
    return GridStep(
        grid_utc=t, last_modified=None if empty else t, fetched_utc=None if empty else t,
        total=None if empty else _K, free=free, y=None if free is None else free / _K,
        inferred=False, out_of_range=False, is_empty=empty, n_obs=0 if empty else 1,
    )


def _from_changes(changed: list[bool]) -> list[GridStep]:
    """F toggles 50 <-> 51 at every step flagged ``changed`` (the pair (i-1, i) changes)."""
    steps: list[GridStep] = []
    free = 50
    for i, c in enumerate(changed):
        if c and i > 0:
            free = 51 if free == 50 else 50
        steps.append(_step(_START + i * GRID_STEP, free))
    return steps


def _hour(i: int) -> int:
    return (_START + i * GRID_STEP).astimezone(_MADRID).hour


def _busy(days: int = 3) -> list[GridStep]:
    """Changes at every step 09-21 local, flat otherwise: detectable (P = 1 there)."""
    n = days * 288
    return _from_changes([9 <= _hour(i) < 22 for i in range(n)])


def _rare(days: int = 3) -> list[GridStep]:
    """One change every 4 steps 09-21 local (P = 0.25 <= 0.32), flat otherwise: not detectable."""
    n = days * 288
    return _from_changes([9 <= _hour(i) < 22 and i % 4 == 0 for i in range(n)])


# ---------------------------------------------------------------------------- D-037 2
def test_detectability_null_marks_q2_not_identifiable_and_zero_in_main() -> None:
    payload = ha.compute_group({"rare": _rare(), "busy": _busy()})
    rows = {r["section_guid"]: r for r in payload["value"]}
    rare, busy = rows["rare"], rows["busy"]
    assert rare["sensitivities"]["detectability"]["open_local"] is None
    assert rare["open_local"] is not None  # quiet_8h itself exists
    assert rare["q2_identifiable"] is False
    assert rare["q2_main_analysis"] == "zero"
    sens = rare["sensitivities"]["q2_active_quiet_8h"]
    assert (sens["open_local"], sens["close_local"]) == (rare["open_local"], rare["close_local"])
    assert busy["q2_identifiable"] is True
    assert busy["q2_main_analysis"] == "quiet_8h"
    assert payload["series_q2_not_identifiable"] == ["rare"]
    assert "q2_active_quiet_8h" in payload["sensitivity_methods"]
    assert "D-037 2" in payload["q2_identifiability_rule"]


def test_q2_active_mask_is_the_q2_activity_rule() -> None:
    steps = _busy(days=2)
    steps[5] = _step(steps[5].grid_utc, None)
    hol = frozenset({steps[300].grid_utc.astimezone(_MADRID).date()})
    mask = q2_active_mask(steps, activity_hours=(22, 6), holidays=hol)
    for s, m in zip(steps, mask, strict=True):
        local = s.grid_utc.astimezone(_MADRID)
        expected = (not s.is_empty) and local.date() not in hol and (
            local.hour >= 22 or local.hour < 6
        )
        assert m is expected


def _reference_load(
    steps: list[GridStep], window: tuple[int, int], *, zero: bool
) -> tuple[int, int, int, int]:
    mask = q2_active_mask(steps, activity_hours=window, holidays=frozenset())
    q2 = q2_frozen_series(steps, activity_hours=window, holidays=frozenset())
    vals = [0.0 if zero else v for v, m in zip(q2, mask, strict=True) if m]
    return (
        len(vals),
        sum(1 for v in vals if v >= 1 / 6 - 1e-12),
        sum(1 for v in vals if v >= 1 / 2 - 1e-12),
        sum(1 for v in vals if v >= 1.0 - 1e-12),
    )


def test_q2_load_by_type_with_quiet_8h_and_with_the_rule() -> None:
    bundle = {"rare": _rare(days=4), "busy": _busy(days=4), "out": _rare(days=4)}
    types = {"rare": "pmr", "busy": "pmr", "out": "pmr"}
    payload = ha.compute_group(bundle, type_by_guid=types, include_guids={"rare", "busy"})
    rows = {r["section_guid"]: r for r in payload["value"]}
    load = payload["q2_load_by_type"]
    tot = {"quiet_8h": [0, 0, 0, 0], "rule_applied": [0, 0, 0, 0]}
    for g in ("rare", "busy"):
        w = (rows[g]["open_local"], rows[g]["close_local"])
        for key, zero in (("quiet_8h", False), ("rule_applied", g == "rare")):
            ref = _reference_load(bundle[g], w, zero=zero)
            tot[key] = [a + b for a, b in zip(tot[key], ref, strict=True)]
    for key in ("quiet_8h", "rule_applied"):
        pmr = load[key]["pmr"]
        n, ge16, ge12, eq1 = tot[key]
        assert pmr["n_series"] == 2  # "out" is not in the main analysis
        assert pmr["n_active_steps"] == n
        assert pmr["frac_q2_ge_1_6"] == pytest.approx(ge16 / n)
        assert pmr["frac_q2_ge_1_2"] == pytest.approx(ge12 / n)
        assert pmr["frac_q2_eq_1"] == pytest.approx(eq1 / n)
    assert load["quiet_8h"]["pmr"]["frac_q2_ge_1_6"] > 0.0  # rare quietness is long
    assert load["rule_applied"]["pmr"]["frac_q2_ge_1_6"] < load["quiet_8h"]["pmr"]["frac_q2_ge_1_6"]
    assert rows["rare"]["q2_load_quiet_8h"]["n_active_steps"] > 0
    assert "denominator" in load["note"]


# ---------------------------------------------------------------------------- m-1
def _amp_series(quiet: range, days: int = 3) -> list[GridStep]:
    q = {h % 24 for h in quiet}
    return _from_changes([_hour(i) not in q for i in range(days * 288)])


def test_tied_starts_are_emitted_and_the_rule_is_kept() -> None:
    w = ha.compute_quiet_window(_amp_series(range(0, 10)))  # ten flat hours: starts 0, 1, 2 tie
    assert w.quiet_start_local == 0
    assert w.tied_starts == (0, 1, 2)
    w2 = ha.compute_quiet_window(_amp_series(range(20, 30)))  # 20-05 flat: 20, 21, 22 tie
    assert w2.quiet_start_local == 20 and w2.tied_starts == (20, 21, 22)
    w3 = ha.compute_quiet_window(_amp_series(range(1, 9)))
    assert w3.tied_starts == (1,)
    payload = ha.compute_group({"t": _amp_series(range(0, 10))})
    row = payload["value"][0]
    assert row["quiet_block"]["tied_starts"] == [0, 1, 2]
    assert "arbitrary" in payload["tie_rule"]
    assert payload["series_with_tied_quiet_starts"] == ["t"]


# ---------------------------------------------------------------------------- m-2
def test_hours_with_few_pairs_are_emitted() -> None:
    steps = _busy(days=4)
    # Hour 3 local only on day 0; hour 4 local on days 0-1 (2 of 4 days: not few).
    keep = []
    for i, s in enumerate(steps):
        day, h = i // 288, _hour(i)
        if (h == 3 and day > 0) or (h == 4 and day > 1):
            keep.append(_step(s.grid_utc, None))
        else:
            keep.append(s)
    payload = ha.compute_group({"g": keep})
    row = payload["value"][0]
    assert row["hours_with_few_pairs"] == [3]
    assert row["n_days_in_period"] == 4
    assert payload["series_with_hours_with_few_pairs"] == ["g"]
    assert "half" in payload["few_pairs_rule"]
    # A series without a window (flat) is not flagged: its profile decides nothing.
    flat = [_step(s.grid_utc, None if s.is_empty else 50) for s in keep]
    payload = ha.compute_group({"f": flat})
    assert payload["value"][0]["hours_with_few_pairs"] == [3]
    assert payload["series_with_hours_with_few_pairs"] == []


# ---------------------------------------------------------------------------- m-3
def test_detectability_rounding_is_declared_with_its_effect() -> None:
    assert pytest.approx(1 - 0.01 ** (1 / 12)) == ha.DETECTABILITY_P_CHANGE_EXACT
    assert ha.DETECTABILITY_P_CHANGE_EXACT < ha.DETECTABILITY_P_CHANGE
    days = 6
    n = days * 288
    hour20 = [i for i in range(n) if _hour(i) == 20]
    chosen = set(hour20[:23])  # 23 / 72 = 0.3194: above 0.3187, not above 0.32
    steps = _from_changes([(9 <= _hour(i) < 20) or i in chosen for i in range(n)])
    payload = ha.compute_group({"g": steps})
    row = payload["value"][0]
    eff = row["sensitivities"]["detectability"]["rounding_effect"]
    assert eff["hours_between_thresholds"] == [20]
    assert (row["sensitivities"]["detectability"]["open_local"],
            row["sensitivities"]["detectability"]["close_local"]) == (9, 20)
    assert (eff["open_local_exact"], eff["close_local_exact"]) == (9, 21)
    assert eff["window_changes"] is True
    assert payload["series_affected_by_detectability_rounding"] == ["g"]
    assert "1 - 0.01^(1/12)" in payload["detectability_threshold_note"]


# ---------------------------------------------------------------------------- m-8
def test_validity_rule_of_validez_series_is_declared_apart() -> None:
    payload = ha.compute_group({"b": _busy()})
    note = payload["validity_rule_note"]
    assert "08-22" in note and "validez_series" in note and "not the q2" in note


# ---------------------------------------------------------------------------- D-038 minor
def test_max_p_change_per_series_shows_the_margin_to_the_threshold() -> None:
    payload = ha.compute_group({"rare": _rare(), "busy": _busy()})
    rows = {r["section_guid"]: r for r in payload["value"]}
    rare = rows["rare"]["sensitivities"]["detectability"]
    busy = rows["busy"]["sensitivities"]["detectability"]
    assert rare["max_p_change"] == pytest.approx(0.25, abs=0.02)
    assert rare["max_p_change"] <= ha.DETECTABILITY_P_CHANGE
    assert busy["max_p_change"] == pytest.approx(1.0)
    assert busy["max_p_change_hour_local"] in range(9, 22)
    assert payload["max_p_change_by_series"] == {
        "busy": busy["max_p_change"], "rare": rare["max_p_change"],
    }


def test_max_p_change_is_none_without_pairs() -> None:
    payload = ha.compute_group({"empty": [_step(_START + i * GRID_STEP, None) for i in range(5)]})
    det = payload["value"][0]["sensitivities"]["detectability"]
    assert det["max_p_change"] is None and det["max_p_change_hour_local"] is None
