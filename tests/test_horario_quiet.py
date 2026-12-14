"""D-036 2: q2 activity window ``quiet_8h`` and its registered sensitivities.

Main method: the window is the complement of the ``quiet_hours`` (default 8) consecutive circular
local hours with the lowest mean |dF|/K (hours without profile count as 0; ties: the smallest
start hour 0..23). Sensitivities in the same output: ``quiet_6h`` and ``detectability`` (an hour is
active when P(dF != 0 in 5 min) > 0.32; window = complement of the longest circular inactive
block). A 0-24 window is impossible for ``quiet_*`` by construction.
"""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.protocol import horario_actividad as ha

_MADRID = ZoneInfo("Europe/Madrid")
_K = 100
# Winter: Madrid = UTC + 1. Start at local midnight.
_START = datetime(2026, 12, 7, 0, 0, tzinfo=_MADRID).astimezone(UTC)


def _step(t: datetime, free: int | None) -> GridStep:
    empty = free is None
    return GridStep(
        grid_utc=t, last_modified=None if empty else t, fetched_utc=None if empty else t,
        total=None if empty else _K, free=free, y=None if free is None else free / _K,
        inferred=False, out_of_range=False, is_empty=empty, n_obs=0 if empty else 1,
    )


def _series(
    amplitude_by_hour: dict[int, int], *, days: int = 3, default: int = 0
) -> list[GridStep]:
    """F alternates by ``amplitude`` (slots) at every step of each local hour (0 = flat)."""
    steps: list[GridStep] = []
    for i in range(days * 288):
        t = _START + i * GRID_STEP
        amp = amplitude_by_hour.get(t.astimezone(_MADRID).hour, default)
        steps.append(_step(t, 50 + (amp if i % 2 else 0)))
    return steps


def _active_except(quiet: range | list[int], amp: int = 4) -> dict[int, int]:
    q = {h % 24 for h in quiet}
    return {h: (0 if h in q else amp) for h in range(24)}


# --------------------------------------------------------------------------------------
# quiet_8h
# --------------------------------------------------------------------------------------
def test_quiet_block_after_midnight_gives_crossing_window() -> None:
    """Quiet 01-09 local (Mamelón-Cristina-like) -> active window 9-1 (open > close)."""
    w = ha.compute_quiet_window(_series(_active_except(range(1, 9))))
    assert (w.open_local, w.close_local) == (9, 1)
    assert w.quiet_start_local == 1


def test_quiet_block_from_midnight_gives_8_24() -> None:
    w = ha.compute_quiet_window(_series(_active_except(range(0, 8))))
    assert (w.open_local, w.close_local) == (8, 24)


def test_quiet_block_ending_at_midnight_gives_0_16() -> None:
    w = ha.compute_quiet_window(_series(_active_except(range(16, 24))))
    assert (w.open_local, w.close_local) == (0, 16)


def test_quiet_block_across_midnight_gives_plain_window() -> None:
    w = ha.compute_quiet_window(_series(_active_except(range(22, 30))))  # 22..05
    assert (w.open_local, w.close_local) == (6, 22)


def test_lowest_mean_block_wins_even_if_not_flat() -> None:
    """Hours 2-9 with small jumps, all other hours larger: the block is 2-9 -> window 10-2."""
    amp = {h: (1 if 2 <= h < 10 else 6) for h in range(24)}
    w = ha.compute_quiet_window(_series(amp))
    assert (w.open_local, w.close_local) == (10, 2)
    # Every pair jumps by the hour's amplitude; the first pair of hour 2 carries hour 1's (6).
    assert w.quiet_mean == pytest.approx((17 / 1200 + 7 / 100) / 8)


def test_ties_take_the_smallest_start_hour() -> None:
    """Ten flat hours 0-9 (hour 0 carries the 23 -> 0 jump): starts 1 and 2 tie at 0 -> 1."""
    w = ha.compute_quiet_window(_series(_active_except(range(0, 10))))
    assert w.quiet_start_local == 1
    assert (w.open_local, w.close_local) == (9, 1)
    # Same ten flat hours placed 20-05: starts 21 and 22 tie -> 21, window 5-21.
    w2 = ha.compute_quiet_window(_series(_active_except(range(20, 30))))
    assert w2.quiet_start_local == 21
    assert (w2.open_local, w2.close_local) == (5, 21)


def test_block_size_is_a_parameter() -> None:
    steps = _series(_active_except(range(1, 9)))
    w6 = ha.compute_quiet_window(steps, quiet_hours=6)
    # Blocks of 6 inside the flat 2-8 (hour 1 carries the 0 -> 1 jump): starts 2, 3 tie -> 2.
    assert (w6.open_local, w6.close_local) == (8, 2)
    with pytest.raises(ValueError, match="quiet_hours"):
        ha.compute_quiet_window(steps, quiet_hours=0)
    with pytest.raises(ValueError, match="quiet_hours"):
        ha.compute_quiet_window(steps, quiet_hours=24)


def test_quiet_window_is_never_0_24() -> None:
    for start in range(24):
        w = ha.compute_quiet_window(_series(_active_except(range(start, start + 8))))
        assert (w.open_local, w.close_local) != (0, 24)
        assert w.open_local != w.close_local


def test_flat_series_has_no_window() -> None:
    w = ha.compute_quiet_window(_series({}, default=0))
    assert w.open_local is None and w.close_local is None
    assert w.note is not None and "flat" in w.note


def test_empty_series_has_no_window() -> None:
    w = ha.compute_quiet_window([_step(_START + i * GRID_STEP, None) for i in range(50)])
    assert w.open_local is None and w.note is not None


def test_hours_without_profile_count_as_quiet() -> None:
    """Data only 08-20 local for 3 days: hours without any pair count as 0 activity."""
    steps = [s for s in _series({h: 4 for h in range(24)})
             if 8 <= s.grid_utc.astimezone(_MADRID).hour < 20]
    w = ha.compute_quiet_window(steps)
    # Twelve hours 20-07 have no profile (0): starts 20..23 and 0 tie -> smallest number, 0.
    assert w.quiet_start_local == 0
    assert (w.open_local, w.close_local) == (8, 24)


def test_window_uses_only_given_steps_prefix_is_stable() -> None:
    """Causality: the window depends only on the steps handed in (the cut), no global state."""
    steps = _series(_active_except(range(1, 9)), days=4)
    cut = steps[: 2 * 288]
    a = ha.compute_quiet_window(cut)
    _ = ha.compute_quiet_window(steps)
    b = ha.compute_quiet_window(cut)
    assert a == b


# --------------------------------------------------------------------------------------
# Detectability sensitivity
# --------------------------------------------------------------------------------------
def test_detectability_window_is_complement_of_longest_inactive_block() -> None:
    # Changes at every step 09-21 local, never otherwise.
    amp = {h: (4 if 9 <= h < 22 else 0) for h in range(24)}
    steps = _series(amp)
    # Alternating F changes at every step: P(change) = 1 in 09-21 (the 09:00 pair also changes).
    w = ha.compute_detectability_window(steps)
    assert (w.open_local, w.close_local) == (9, 22)


def test_detectability_crossing_and_strict_threshold() -> None:
    amp = {h: (4 if (h >= 20 or h < 3) else 0) for h in range(24)}
    w = ha.compute_detectability_window(_series(amp))
    assert (w.open_local, w.close_local) == (20, 3)


def test_detectability_all_hours_active_is_0_24_and_none_active_is_null() -> None:
    w = ha.compute_detectability_window(_series({}, default=2))
    assert (w.open_local, w.close_local) == (0, 24)
    flat = ha.compute_detectability_window(_series({}, default=0))
    assert flat.open_local is None and flat.note is not None


def test_detectability_threshold_is_strict_and_parametric() -> None:
    """P(change) = 0.5 in every hour (alternating jumps every other step pair)."""
    steps: list[GridStep] = []
    free = 50
    for i in range(3 * 288):
        if i % 2 == 0:
            free = 50 if free == 51 else 51
        steps.append(_step(_START + i * GRID_STEP, free))
    probs = ha._hourly_change_probability(steps)
    assert all(p == pytest.approx(0.5, abs=0.02) for p in probs.values())
    assert ha.compute_detectability_window(steps).open_local == 0  # 0.5 > 0.32
    assert ha.compute_detectability_window(steps, p_change=0.6).open_local is None


def test_detectability_default_threshold_is_0_32() -> None:
    assert ha.DETECTABILITY_P_CHANGE == 0.32


# --------------------------------------------------------------------------------------
# Group output
# --------------------------------------------------------------------------------------
def test_group_output_main_window_and_sensitivities() -> None:
    payload = ha.compute_group({
        "mamelon": _series(_active_except(range(1, 9))),
        "flat": _series({}, default=0),
    })
    assert payload["method"] == "quiet_8h"
    assert payload["quiet_hours"] == 8
    rows = {r["section_guid"]: r for r in payload["value"]}
    m = rows["mamelon"]
    assert (m["open_local"], m["close_local"]) == (9, 1)
    assert m["crosses_midnight"] is True
    assert m["window_24h"] is False
    assert m["quiet_block"]["start_local"] == 1 and m["quiet_block"]["hours"] == 8
    sens = m["sensitivities"]
    assert (sens["quiet_6h"]["open_local"], sens["quiet_6h"]["close_local"]) == (8, 2)
    assert sens["detectability"]["p_change_threshold"] == 0.32
    assert (sens["detectability"]["open_local"], sens["detectability"]["close_local"]) == (9, 1)
    f = rows["flat"]
    assert f["open_local"] is None and f["crosses_midnight"] is False
    assert payload["series_with_window_24h"] == []
    assert len(payload["alternatives_explored"]) == 13
    assert "quiet_8h" in payload["alternatives_explored"]
    assert "D-036" in payload["justification"]


def test_group_quiet_hours_parameter_changes_main_window() -> None:
    payload = ha.compute_group({"a": _series(_active_except(range(1, 9)))}, quiet_hours=6)
    assert payload["method"] == "quiet_6h"
    row = payload["value"][0]
    assert (row["open_local"], row["close_local"]) == (8, 2)
