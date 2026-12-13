"""Benchmark levels by fault episodes defined beforehand (D-032 7 and 9; spec §5).

* q1: maximal runs of consecutive empty grid steps; magnitude = length in steps, capped at the q1
  window (12 steps).
* q2: maximal unchanged runs inside the series' activity window (no holidays) whose active
  duration exceeds the p99 of the active runs of the healthy (main-analysis) series; magnitude in
  hours.
* q3: maximal runs of steps whose publication in force at the emission instant is older than
  10 min; magnitude = maximum age of the episode in minutes.
* q4: in-range steps with q4 = 1 (score >= the run's maximum), a contiguous jump and dF != 0;
  magnitude |dF|/K; levels per car-park type. Out-of-range steps are counted apart.

With 20 episodes or more the levels are p25/p50/p75/p95 of the magnitudes (``empirical``); with
fewer, design levels (``design``): q1 1/3/6/12 steps, q2 1/2/4/6 h, q3 10/20/30/60 min, q4 1, 2,
ceil(K/2) and K slots with K the modal capacity of each series (K >= 5); with K <= 4 the series
gets only out-of-range injections at 1, 2, 3 and 4 slots above K or below 0 (D-035 1, 6). q2 is
per car-park type, PMR always design, magnitude capped at 6 h and levels strictly increasing
(D-035 2); q3 capped at 60 min (D-035 3). Everything comes from the real
detectors (D-031 5, D-032 H-5); the q4 maximum is the one of the same run (D-032 H-4).
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from zoneinfo import ZoneInfo

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.protocol import niveles_benchmark
from carpark.protocol.niveles_benchmark import MIN_EPISODES, percentile_levels
from conftest import level_inputs

_START = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
_MADRID = ZoneInfo("Europe/Madrid")
_LEVEL_NAMES = ("mild", "median", "high", "extreme")


def _gs(i: int, free: int, total: int = 100) -> GridStep:
    t = _START + i * GRID_STEP
    lm = t + timedelta(seconds=6)
    return GridStep(
        grid_utc=t, last_modified=lm, fetched_utc=lm + timedelta(seconds=2), total=total,
        free=free, y=free / total, inferred=False, out_of_range=free < 0 or free > total,
        is_empty=False, n_obs=1, snapshot_id=i,
    )


def _hole(i: int) -> GridStep:
    return replace(
        _gs(i, 0), last_modified=None, fetched_utc=None, total=None, free=None, y=None,
        out_of_range=False, is_empty=True, n_obs=0, snapshot_id=None,
    )


def _alternating(n: int, total: int = 100) -> list[GridStep]:
    """F changes at every step (runs of one step), no holes."""
    return [_gs(i, 10 + (i % 2), total) for i in range(n)]


def _levels(values: tuple[float, ...]) -> dict[str, float]:
    return dict(zip(_LEVEL_NAMES, values, strict=True))


def test_no_reimplementation_of_detectors_left() -> None:
    for name in ("_q1_series", "_q2_series", "_q3_series", "_q4_series"):
        assert not hasattr(niveles_benchmark, name)
    assert MIN_EPISODES == 20


# --------------------------------------------------------------------------------------
# q1
# --------------------------------------------------------------------------------------
def _with_hole_runs(lengths: list[int]) -> list[GridStep]:
    steps: list[GridStep] = []
    i = 0
    for length in lengths:
        for _ in range(3):
            steps.append(_gs(i, 10 + (i % 2)))
            i += 1
        for _ in range(length):
            steps.append(_hole(i))
            i += 1
    steps.append(_gs(i, 10))
    return steps


def test_q1_nineteen_episodes_use_design_levels() -> None:
    steps = _with_hole_runs([2] * 19)
    obs, inputs = level_inputs({"g": steps})
    q1 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q1"]
    assert q1 == {
        "source": "design", "n_episodes": 19, "unit": "steps",
        "levels": _levels((1, 3, 6, 12)),
    }


def test_q1_twenty_episodes_use_capped_empirical_levels() -> None:
    lengths = [1, 2, 3, 4, 5] * 3 + [12, 13, 20, 30, 40]  # 20 runs, five above the 12-step cap
    steps = _with_hole_runs(lengths)
    obs, inputs = level_inputs({"g": steps})
    q1 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q1"]
    assert q1["source"] == "empirical"
    assert q1["n_episodes"] == 20
    assert q1["levels"] == percentile_levels([float(min(n, 12)) for n in lengths])
    assert q1["levels"]["extreme"] == 12.0  # capped at the q1 window


# --------------------------------------------------------------------------------------
# q2
# --------------------------------------------------------------------------------------
def _with_frozen_runs(long_steps: list[int], n_short: int = 2400) -> list[GridStep]:
    """``n_short`` one-step runs (5 active min each) and one long unchanged run per entry."""
    steps: list[GridStep] = []
    i = 0
    per_gap = n_short // (len(long_steps) + 1)
    for k, length in enumerate(long_steps):
        for _ in range(per_gap):
            steps.append(_gs(i, 10 + (i % 2)))
            i += 1
        for _ in range(length):
            steps.append(_gs(i, 50 + k))  # distinct from both neighbours
            i += 1
    for _ in range(n_short - per_gap * len(long_steps)):
        steps.append(_gs(i, 10 + (i % 2)))
        i += 1
    return steps


def _q2(bundle: dict[str, list[GridStep]], types: dict[str, str]):  # type: ignore[no-untyped-def]
    obs, inputs = level_inputs(bundle, activity=(0, 24))
    inputs = replace(inputs, type_by_guid=types)
    return niveles_benchmark.compute_group(bundle, obs, inputs)["value"]["q2"]


def test_q2_nineteen_episodes_in_a_type_use_design_levels() -> None:
    steps = _with_frozen_runs([24 + k for k in range(19)])
    q2 = _q2({"g": steps}, {"g": "underground"})["underground"]
    assert q2["source"] == "design"
    assert q2["design_reason"] == "fewer_than_min_episodes"
    assert q2["n_episodes"] == 19
    assert q2["unit"] == "hours"
    assert q2["levels"] == _levels((1, 2, 4, 6))


def test_q2_twenty_episodes_capped_at_six_hours() -> None:
    """D-035 2d: the magnitude is capped at 6 h (q2 saturates there)."""
    lengths = [24 + 3 * k for k in range(20)]  # 2 h .. 6 h 45 min; three above 6 h
    steps = _with_frozen_runs(lengths)
    q2 = _q2({"g": steps}, {"g": "underground"})["underground"]
    assert q2["source"] == "empirical"
    assert q2["design_reason"] is None
    assert q2["n_episodes"] == 20
    assert q2["n_episodes_capped"] == 3
    assert q2["cap_hours"] == 6.0
    # The p99 of the ~2400 one-step runs plus the 20 long ones falls below every long run.
    assert q2["episode_threshold_hours"] < 2.0
    assert q2["levels"] == percentile_levels([min(n * 5 / 60, 6.0) for n in lengths])
    assert q2["levels"]["extreme"] == 6.0


@pytest.mark.parametrize(
    "lengths",
    [
        [100] * 20,  # every episode above 6 h: all four levels at the cap
        [36] * 10 + [80] * 10,  # median = high = extreme = 6 h after the cap
        [36] * 20,  # 20 equal episodes of 3 h: not strictly increasing even without the cap
    ],
)
def test_q2_levels_not_strictly_increasing_fall_back_to_design(lengths: list[int]) -> None:
    """D-035 2d: empirical levels must be strictly increasing after the cap, else design."""
    steps = _with_frozen_runs(lengths)
    q2 = _q2({"g": steps}, {"g": "underground"})["underground"]
    assert q2["n_episodes"] == 20
    assert q2["source"] == "design"
    assert q2["design_reason"] == "levels_not_strictly_increasing"
    assert q2["levels"] == _levels((1, 2, 4, 6))
    rejected = q2["empirical_levels_capped"]
    assert rejected == percentile_levels([min(n * 5 / 60, 6.0) for n in lengths])
    assert not all(a < b for a, b in pairwise(rejected.values()))


def test_q2_threshold_and_levels_are_per_type() -> None:
    """D-035 2c: the p99 threshold and the 20-episode rule are applied per car-park type.

    The street series has 30 runs of 3 h among ~2400 one-step runs: its own p99 is 3 h, so none
    of them is an episode, although with a threshold pooled with the underground series (whose
    p99 is 5 min) all 30 would be.
    """
    under = _with_frozen_runs([24 + 3 * k for k in range(20)])
    street = _with_frozen_runs([36] * 30)
    q2 = _q2({"u": under, "s": street}, {"u": "underground", "s": "street"})
    assert q2["street"]["episode_threshold_hours"] == 3.0
    assert q2["street"]["n_episodes"] == 0
    assert q2["street"]["source"] == "design"
    assert q2["street"]["n_series"] == 1
    assert q2["underground"]["episode_threshold_hours"] < 2.0
    assert q2["underground"]["n_episodes"] == 20
    assert q2["underground"]["source"] == "empirical"
    # Twenty episodes split between two types: neither reaches 20.
    a = _with_frozen_runs([24 + 3 * k for k in range(10)])
    b = _with_frozen_runs([25 + 3 * k for k in range(10)])
    split = _q2({"a": a, "b": b}, {"a": "underground", "b": "street"})
    assert split["underground"]["n_episodes"] == split["street"]["n_episodes"] == 10
    assert split["underground"]["source"] == split["street"]["source"] == "design"
    same = _q2({"a": a, "b": b}, {"a": "underground", "b": "underground"})
    assert same["underground"]["n_episodes"] == 20


def test_q2_pmr_always_uses_design_levels_and_does_not_enter_the_thresholds() -> None:
    """D-035 2b: PMR series are out of the empirical q2 levels (q2 not identifiable there)."""
    pmr = _with_frozen_runs([24 + 3 * k for k in range(30)])
    under = _with_frozen_runs([24 + 3 * k for k in range(20)])
    q2 = _q2({"p": pmr, "u": under}, {"p": "pmr", "u": "underground"})
    assert q2["pmr"]["source"] == "design"
    assert q2["pmr"]["design_reason"] == "pmr_not_identifiable"
    assert q2["pmr"]["levels"] == _levels((1, 2, 4, 6))
    assert q2["pmr"]["n_episodes"] is None
    assert q2["pmr"]["episode_threshold_hours"] is None
    assert q2["pmr"]["n_series"] == 1
    alone = _q2({"u": under}, {"u": "underground"})
    assert q2["underground"] == alone["underground"]


def test_q2_counts_only_active_minutes_and_skips_holidays() -> None:
    """Inactive hours and holidays do not add to the run: a run inside them is no episode."""
    steps = _with_frozen_runs([24 + k for k in range(20)])
    obs, inputs = level_inputs({"g": steps}, activity=(0, 24))
    holidays = frozenset(s.grid_utc.astimezone(_MADRID).date() for s in steps)
    inputs = replace(inputs, holidays=holidays, type_by_guid={"g": "underground"})
    q2 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q2"]
    assert q2["underground"]["n_episodes"] == 0
    assert q2["underground"]["source"] == "design"


# --------------------------------------------------------------------------------------
# q3
# --------------------------------------------------------------------------------------
def test_q3_nineteen_episodes_use_design_levels() -> None:
    steps = _with_hole_runs([2] * 19)  # two missing publications: one step older than 10 min
    obs, inputs = level_inputs({"g": steps})
    q3 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q3"]
    assert q3 == {
        "source": "design", "n_episodes": 19, "unit": "minutes",
        "levels": _levels((10, 20, 30, 60)), "cap_minutes": 60.0, "n_episodes_capped": 0,
    }


def test_q3_twenty_episodes_use_the_maximum_age_of_each() -> None:
    lengths = [2] * 10 + [3] * 10  # max ages 11.4 min and 16.4 min at the emission instant
    steps = _with_hole_runs(lengths)
    obs, inputs = level_inputs({"g": steps})
    q3 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q3"]
    assert q3["source"] == "empirical"
    assert q3["n_episodes"] == 20
    ages = [10 + 84 / 60] * 10 + [15 + 84 / 60] * 10
    expected = percentile_levels(ages)
    for name in _LEVEL_NAMES:
        assert q3["levels"][name] == pytest.approx(expected[name])


def test_q3_magnitude_is_capped_at_sixty_minutes() -> None:
    """D-035 3: q3 magnitude capped at 60 min (the q3 scale)."""
    lengths = [2] * 10 + [20] * 10  # max ages 11.4 min and 101.4 min at the emission instant
    steps = _with_hole_runs(lengths)
    obs, inputs = level_inputs({"g": steps})
    q3 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q3"]
    assert q3["n_episodes"] == 20
    assert q3["cap_minutes"] == 60.0
    assert q3["n_episodes_capped"] == 10
    expected = percentile_levels([10 + 84 / 60] * 10 + [60.0] * 10)
    for name in _LEVEL_NAMES:
        assert q3["levels"][name] == pytest.approx(expected[name])
    assert q3["levels"]["extreme"] == 60.0


def test_one_missing_publication_is_not_a_q3_episode() -> None:
    steps = _with_hole_runs([1] * 25)  # age 6.4 min at the emission instant: below 10 min
    obs, inputs = level_inputs({"g": steps})
    payload = niveles_benchmark.compute_group({"g": steps}, obs, inputs)
    assert payload["value"]["q3"]["n_episodes"] == 0
    assert payload["value"]["q1"]["n_episodes"] == 25


# --------------------------------------------------------------------------------------
# q4 by car-park type
# --------------------------------------------------------------------------------------
_FAULT_START = 4 * 288


def _fault_levels(n_faults: int, free0: int = 50) -> list[int]:
    """F after each fault: up by 6 + k slots from ``free0`` (even k), back to ``free0`` (odd k)."""
    return [free0 + 6 + k if k % 2 == 0 else free0 for k in range(n_faults)]


def _fault_magnitudes(n_faults: int, total: int = 100, free0: int = 50) -> list[float]:
    seq = [free0, *_fault_levels(n_faults, free0)]
    return [abs(b - a) / total for a, b in pairwise(seq)]


def _with_q4_faults(n_faults: int, total: int = 100, free0: int = 50) -> list[GridStep]:
    """4 quiet days (F constant, so the same-hour history is all zero jumps), then ``n_faults``
    in-range step changes of >= 6 slots on day 4, 30 min apart (score >= 6 > max 5: q4 = 1)."""
    steps = [_gs(i, free0, total) for i in range(_FAULT_START)]
    i = len(steps)
    for free in _fault_levels(n_faults, free0):
        for _ in range(6):
            steps.append(_gs(i, free, total))
            i += 1
    return steps


def _q4_inputs(bundle: dict[str, list[GridStep]], types: dict[str, str]):  # type: ignore[no-untyped-def]
    obs, inputs = level_inputs(bundle, q4_max_score=5.0)
    return obs, replace(inputs, type_by_guid=types)


def test_q4_nineteen_episodes_in_a_type_use_design_levels_in_slots() -> None:
    steps = _with_q4_faults(19)
    obs, inputs = _q4_inputs({"u": steps}, {"u": "underground"})
    q4 = niveles_benchmark.compute_group({"u": steps}, obs, inputs)["value"]["q4"]
    under = q4["underground"]
    assert under["source"] == "design"
    assert under["n_episodes"] == 19
    assert under["unit"] == "slots"
    assert under["levels"] is None
    assert under["levels_by_series"]["u"] == {
        "K_modal": 100, "q4_injection": "in_range", "levels": _levels((1, 2, 50, 100)),
        "levels_strictly_increasing": True, "levels_within_K": True,
    }
    assert under["series_out_of_range_only"] == []


def test_q4_twenty_episodes_in_a_type_use_empirical_magnitudes() -> None:
    steps = _with_q4_faults(20)
    obs, inputs = _q4_inputs({"u": steps}, {"u": "underground"})
    q4 = niveles_benchmark.compute_group({"u": steps}, obs, inputs)["value"]["q4"]
    under = q4["underground"]
    assert under["source"] == "empirical"
    assert under["n_episodes"] == 20
    assert under["unit"] == "abs_dF_over_K"
    assert under["levels"] == percentile_levels(_fault_magnitudes(20))
    # The other types have no series here: design, no episodes.
    assert q4["street"]["n_episodes"] == 0 and q4["street"]["source"] == "design"
    assert q4["pmr"]["n_episodes"] == 0 and q4["pmr"]["source"] == "design"


def test_q4_types_are_pooled_separately() -> None:
    a, b = _with_q4_faults(12), _with_q4_faults(12)
    bundle = {"a": a, "b": b}
    obs, inputs = _q4_inputs(bundle, {"a": "street", "b": "street"})
    q4 = niveles_benchmark.compute_group(bundle, obs, inputs)["value"]["q4"]
    assert q4["street"]["n_episodes"] == 24
    assert q4["street"]["source"] == "empirical"
    obs, inputs = _q4_inputs(bundle, {"a": "street", "b": "underground"})
    q4 = niveles_benchmark.compute_group(bundle, obs, inputs)["value"]["q4"]
    assert q4["street"]["n_episodes"] == q4["underground"]["n_episodes"] == 12
    assert q4["street"]["source"] == q4["underground"]["source"] == "design"


def test_q4_zero_jump_and_normal_movements_are_not_episodes() -> None:
    """q4 = 1 needs score >= max; one-slot moves score 1 (< 5) and zero jumps have no magnitude."""
    steps = [_gs(i, 50 + (1 if (i // 7) % 2 else 0)) for i in range(5 * 288)]
    obs, inputs = _q4_inputs({"u": steps}, {"u": "underground"})
    q4 = niveles_benchmark.compute_group({"u": steps}, obs, inputs)["value"]["q4"]
    assert q4["underground"]["n_episodes"] == 0


def test_q4_out_of_range_is_counted_apart_not_as_an_episode() -> None:
    steps = _with_q4_faults(20)
    idx = _FAULT_START  # the first fault step becomes F < 0
    steps[idx] = _gs(idx, -2)
    obs, inputs = _q4_inputs({"u": steps}, {"u": "underground"})
    payload = niveles_benchmark.compute_group({"u": steps}, obs, inputs)
    under = payload["value"]["q4"]["underground"]
    assert under["n_out_of_range"] == 1
    assert payload["components"]["q4_n_steps_out_of_range"] == 1
    # The artefact and the recovery after it are not episodes (no contiguous in-range jump).
    assert under["n_episodes"] == 19


_OUT_OF_RANGE_SLOTS = _levels((1, 2, 3, 4))


@pytest.mark.parametrize(
    ("caps", "k_modal"),
    [
        ([1] * 10, 1),
        ([2] * 10, 2),
        ([3] * 10, 3),
        ([4] * 10, 4),
        ([3] * 5 + [4] * 6, 4),
        ([4] * 5 + [3] * 5, 4),  # tie: the larger K
    ],
)
def test_q4_series_with_k_up_to_four_inject_only_out_of_range(
    caps: list[int], k_modal: int
) -> None:
    """D-035 1 and 6: with K <= 4 only out-of-range values, 1-4 slots above K or below 0."""
    steps = [_gs(i, 0, total=k) for i, k in enumerate(caps)]
    obs, inputs = _q4_inputs({"p": steps}, {"p": "pmr"})
    pmr = niveles_benchmark.compute_group({"p": steps}, obs, inputs)["value"]["q4"]["pmr"]
    entry = pmr["levels_by_series"]["p"]
    assert entry["K_modal"] == k_modal
    assert entry["q4_injection"] == "out_of_range_only"
    assert entry["reason"] == "K<=4"
    assert entry["levels"] is None  # no in-range jump is injected
    assert entry["out_of_range_slots"] == _OUT_OF_RANGE_SLOTS  # no duplicates dropped
    assert pmr["series_out_of_range_only"] == ["p"]
    assert "modal" in pmr["k_rule"]


@pytest.mark.parametrize(
    ("k", "levels"), [(5, (1, 2, 3, 5)), (6, (1, 2, 3, 6)), (80, (1, 2, 40, 80))]
)
def test_q4_series_with_k_five_or_more_use_the_design_levels(
    k: int, levels: tuple[int, ...]
) -> None:
    steps = [_gs(i, 0, total=k) for i in range(10)]
    obs, inputs = _q4_inputs({"s": steps}, {"s": "street"})
    street = niveles_benchmark.compute_group({"s": steps}, obs, inputs)["value"]["q4"]["street"]
    assert street["levels_by_series"]["s"] == {
        "K_modal": k, "q4_injection": "in_range", "levels": _levels(levels),
        "levels_strictly_increasing": True, "levels_within_K": True,
    }
    assert math.ceil(k / 2) == levels[2]
    assert street["series_out_of_range_only"] == []


def test_q4_small_k_series_in_an_empirical_type_still_inject_only_out_of_range() -> None:
    """D-035 6 applies to EVERY series with K <= 4, also in a type with empirical levels."""
    big = _with_q4_faults(20)
    small = [_gs(i, 1, total=3) for i in range(20)]
    bundle = {"u": big, "x": small}
    obs, inputs = _q4_inputs(bundle, {"u": "underground", "x": "underground"})
    under = niveles_benchmark.compute_group(bundle, obs, inputs)["value"]["q4"]["underground"]
    assert under["source"] == "empirical"
    assert under["series_out_of_range_only"] == ["x"]
    assert set(under["levels_by_series"]) == {"x"}
    assert under["levels_by_series"]["x"]["q4_injection"] == "out_of_range_only"


# --------------------------------------------------------------------------------------
# Inputs and bookkeeping
# --------------------------------------------------------------------------------------
def test_q4_max_score_is_an_input_and_is_used() -> None:
    """H-4: the max passed in is the one recorded and used (the episodes change with it)."""
    steps = _with_q4_faults(20)
    obs, low = _q4_inputs({"u": steps}, {"u": "underground"})
    high = replace(low, q4_max_score=50.0)
    p_low = niveles_benchmark.compute_group({"u": steps}, obs, low)
    p_high = niveles_benchmark.compute_group({"u": steps}, obs, high)
    assert p_low["components"]["q4_max_score"] == 5.0
    assert p_high["components"]["q4_max_score"] == 50.0
    assert (
        p_low["value"]["q4"]["underground"]["n_episodes"]
        > p_high["value"]["q4"]["underground"]["n_episodes"]
    )
    with pytest.raises(TypeError):
        niveles_benchmark.compute_group({"u": steps})  # type: ignore[call-arg]


def test_series_without_activity_window_is_left_out_of_q2_and_reported() -> None:
    steps = _alternating(300)
    observations, inputs = level_inputs({"g": steps, "h": steps})
    inputs = replace(inputs, activity_by_guid={"g": (8, 22), "h": None})
    payload = niveles_benchmark.compute_group({"g": steps, "h": steps}, observations, inputs)
    assert payload["components"]["q2_series_without_activity_window"] == ["h"]
    assert payload["components"]["q2"]["n_values"] == len(steps)
    assert payload["components"]["q1"]["n_values"] == 2 * len(steps)


def test_output_declares_source_and_episode_count_for_every_detector() -> None:
    steps = _alternating(300)
    obs, inputs = level_inputs({"g": steps})
    value = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]
    for q in ("q1", "q3"):
        assert value[q]["source"] in {"empirical", "design"}
        assert isinstance(value[q]["n_episodes"], int)
    for t in ("underground", "street", "pmr"):
        for q in ("q2", "q4"):
            assert value[q][t]["source"] in {"empirical", "design"}
        assert isinstance(value["q4"][t]["n_episodes"], int)
        assert value["q2"][t]["design_reason"] in {
            None, "pmr_not_identifiable", "fewer_than_min_episodes",
            "levels_not_strictly_increasing",
        }
    assert value["q2"]["pmr"]["n_episodes"] is None  # PMR: not identifiable, never counted
    assert isinstance(value["q2"]["unknown"]["n_episodes"], int)  # no type given: "unknown"
