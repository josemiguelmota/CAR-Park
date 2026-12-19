"""Benchmark levels: the proposal's initial levels, adjusted only with real faults (D-036 1-4).

Initial levels (``source: proposal_initial``, the research proposal's degradation benchmark
table): q1 random loss 5/10/20/40 % (never fitted) and consecutive loss 15/30/60/120 min (3/6/12/24
steps); q2 frozen counter 30 min/1/3/6 h in every car-park type (a q2 episode is only a verified
source failure, none in the main analysis); q3 delay 5/15/30/60 min. The 20-episode rule (D-032 9)
only ADJUSTS q1 consecutive loss and q3 (``source: empirical``, p25/p50/p75/p95 of the episode
magnitudes; q1 capped at 120 min (D-037 6), q3 at 60 min). q4 is empirical per car-park type with
>= 20 episodes and a declared design concretisation elsewhere (D-032 7, D-036 4, D-037 0), with the
declared injection rules (m-1, m-2a, m-2b, m-5). Everything comes
from the real detectors (D-031 5, D-032 H-5); the q4 maximum is the one of the same run (H-4).
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from zoneinfo import ZoneInfo

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.protocol import niveles_benchmark, validez_series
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


def test_q1_random_loss_is_the_proposal_level_never_fitted() -> None:
    """D-036 1 + author: random loss 5/10/20/40 % from the proposal, no fitting rule."""
    for lengths in ([2] * 19, [1, 2, 3, 4, 5] * 6):
        steps = _with_hole_runs(lengths)
        obs, inputs = level_inputs({"g": steps})
        q1 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q1"]
        assert q1["random_loss"] == {
            "source": "proposal_initial", "unit": "percent_of_steps",
            "levels": _levels((5, 10, 20, 40)), "fitting_rule": None,
        }


def test_q1_consecutive_loss_nineteen_episodes_use_the_proposal_levels() -> None:
    steps = _with_hole_runs([2] * 19)
    obs, inputs = level_inputs({"g": steps})
    q1 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q1"]
    cons = q1["consecutive_loss"]
    assert cons["source"] == "proposal_initial"
    assert cons["n_episodes"] == 19
    assert cons["unit"] == "minutes"
    assert cons["levels"] == _levels((15, 30, 60, 120))
    assert cons["levels_steps"] == _levels((3, 6, 12, 24))
    assert cons["cap_minutes"] == 120.0  # D-037 6


def test_q1_consecutive_loss_twenty_episodes_adjust_with_the_cap() -> None:
    lengths = [1, 2, 3, 4, 5] * 3 + [12, 13, 20, 30, 40]  # 20 runs, two above the 24-step cap
    steps = _with_hole_runs(lengths)
    obs, inputs = level_inputs({"g": steps})
    cons = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q1"][
        "consecutive_loss"
    ]
    assert cons["source"] == "empirical"
    assert cons["n_episodes"] == 20
    assert cons["n_runs_capped"] == 2
    steps_lv = percentile_levels([float(min(n, 24)) for n in lengths])
    assert cons["levels_steps"] == steps_lv
    assert cons["levels"] == {k: v * 5.0 for k, v in steps_lv.items()}
    assert cons["levels"]["extreme"] <= 120.0  # capped at 120 min (D-037 6)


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


def _q2_payload(bundle: dict[str, list[GridStep]], types: dict[str, str]):  # type: ignore[no-untyped-def]
    obs, inputs = level_inputs(bundle, activity=(0, 24))
    inputs = replace(inputs, type_by_guid=types)
    return niveles_benchmark.compute_group(bundle, obs, inputs)


@pytest.mark.parametrize("n_long", [0, 19, 40])
def test_q2_uses_the_proposal_levels_in_every_type(n_long: int) -> None:
    """D-036 3: whatever the long unchanged runs, q2 uses 0.5/1/3/6 h in every type."""
    steps = _with_frozen_runs([24 + 3 * k for k in range(n_long)])
    bundle = {"u": steps, "s": steps, "p": steps}
    payload = _q2_payload(bundle, {"u": "underground", "s": "street", "p": "pmr"})
    q2 = payload["value"]["q2"]
    assert q2["source"] == "proposal_initial"
    assert q2["unit"] == "hours"
    assert q2["levels"] == _levels((0.5, 1, 3, 6))
    assert q2["cap_hours"] == 6.0
    assert q2["n_verified_source_failure_series_in_pool"] == 0
    assert "verified source failure" in q2["episode_definition"]
    assert set(q2["applies_to_types"]) >= {"underground", "street", "pmr"}
    for gone in ("episode_threshold_hours", "design_reason", "empirical_levels_capped"):
        assert gone not in q2


def test_q2_long_runs_are_only_descriptive_in_components() -> None:
    steps = _with_frozen_runs([24 + 3 * k for k in range(20)])
    payload = _q2_payload({"u": steps, "p": steps}, {"u": "underground", "p": "pmr"})
    desc = payload["components"]["descriptive_only"]["q2_unchanged_runs_by_type"]
    assert "not fault episodes" in desc["note"]
    under = desc["underground"]
    assert under["p99_active_run_hours"] < 2.0
    assert under["n_runs_above_p99"] == 20
    assert under["n_runs_above_6h"] == 3
    assert desc["pmr"]["p99_active_run_hours"] is None  # PMR: q2 not identifiable


def test_q2_verified_failures_outside_the_pool_are_listed_not_counted() -> None:
    """The verified source failures are excluded series (D-024); they adjust nothing."""
    steps = _with_frozen_runs([24])
    cisnes = validez_series.LOS_CISNES_GUID
    bundle = {"u": steps, cisnes: steps}
    obs, inputs = level_inputs(bundle, activity=(0, 24))
    payload = niveles_benchmark.compute_group(bundle, obs, inputs, include_guids={"u"})
    q2 = payload["value"]["q2"]
    assert q2["n_verified_source_failure_series_in_pool"] == 0
    assert q2["verified_source_failure_series_excluded"] == [cisnes]
    assert q2["source"] == "proposal_initial"


def test_q2_descriptive_runs_count_only_active_minutes_and_skip_holidays() -> None:
    steps = _with_frozen_runs([24 + k for k in range(20)])
    obs, inputs = level_inputs({"g": steps}, activity=(0, 24))
    holidays = frozenset(s.grid_utc.astimezone(_MADRID).date() for s in steps)
    inputs = replace(inputs, holidays=holidays, type_by_guid={"g": "underground"})
    payload = niveles_benchmark.compute_group({"g": steps}, obs, inputs)
    desc = payload["components"]["descriptive_only"]["q2_unchanged_runs_by_type"]
    assert desc["underground"]["n_active_runs"] == 0


# --------------------------------------------------------------------------------------
# q3
# --------------------------------------------------------------------------------------
def test_q3_nineteen_episodes_use_the_proposal_levels() -> None:
    steps = _with_hole_runs([2] * 19)  # two missing publications: one step older than 10 min
    obs, inputs = level_inputs({"g": steps})
    q3 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q3"]
    assert q3["source"] == "proposal_initial"
    assert q3["n_episodes"] == 19 and q3["n_runs"] == 19
    assert q3["unit"] == "minutes" and q3["levels"] == _levels((5, 15, 30, 60))
    assert q3["cap_minutes"] == 60.0 and q3["n_runs_capped"] == 0
    assert q3["minimum_level_minutes"] == 5 and q3["episode_threshold_minutes"] == 10.0
    assert q3["empirical_levels_rejected"] is None
    assert "20" in q3["fitting_rule"]


def test_q3_twenty_episodes_use_the_maximum_age_of_each() -> None:
    # Max age at the emission instant of a run of L holes: 5 L + 1.4 min (11.4 ... 56.4).
    lengths = list(range(2, 12)) * 2
    steps = _with_hole_runs(lengths)
    obs, inputs = level_inputs({"g": steps})
    q3 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q3"]
    assert q3["source"] == "empirical"
    assert q3["n_episodes"] == 20
    ages = [5 * n + 84 / 60 for n in lengths]
    expected = percentile_levels(ages)
    for name in _LEVEL_NAMES:
        assert q3["levels"][name] == pytest.approx(expected[name])


def test_q3_magnitude_is_capped_at_sixty_minutes() -> None:
    """D-035 3: q3 magnitude capped at 60 min (the q3 scale)."""
    lengths = list(range(2, 12)) * 2
    lengths[-1] = 20  # the last run: 101.4 min -> capped at 60
    steps = _with_hole_runs(lengths)
    obs, inputs = level_inputs({"g": steps})
    q3 = niveles_benchmark.compute_group({"g": steps}, obs, inputs)["value"]["q3"]
    assert q3["n_episodes"] == 20
    assert q3["cap_minutes"] == 60.0
    assert q3["n_runs_capped"] == 1
    assert q3["source"] == "empirical"
    expected = percentile_levels([min(5 * n + 84 / 60, 60.0) for n in lengths])
    for name in _LEVEL_NAMES:
        assert q3["levels"][name] == pytest.approx(expected[name])
    assert 56.4 < q3["levels"]["extreme"] < 60.0


def test_one_missing_publication_is_not_a_q3_episode() -> None:
    steps = _with_hole_runs([1] * 25)  # age 6.4 min at the emission instant: below 10 min
    obs, inputs = level_inputs({"g": steps})
    payload = niveles_benchmark.compute_group({"g": steps}, obs, inputs)
    assert payload["value"]["q3"]["n_episodes"] == 0
    assert payload["value"]["q1"]["consecutive_loss"]["n_episodes"] == 25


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


def test_q4_nineteen_episodes_in_a_type_use_the_design_levels_in_slots() -> None:
    steps = _with_q4_faults(19)
    obs, inputs = _q4_inputs({"u": steps}, {"u": "underground"})
    q4 = niveles_benchmark.compute_group({"u": steps}, obs, inputs)["value"]["q4"]
    under = q4["underground"]
    assert under["source"] == "design"  # D-037 0: never proposal_initial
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


def test_output_declares_source_and_cites_the_proposal() -> None:
    steps = _alternating(300)
    obs, inputs = level_inputs({"g": steps})
    payload = niveles_benchmark.compute_group({"g": steps}, obs, inputs)
    value = payload["value"]
    sources = {"proposal_initial", "empirical"}
    q4_sources = {"empirical", "design"}  # D-037 0
    assert value["q1"]["random_loss"]["source"] == "proposal_initial"
    assert value["q1"]["consecutive_loss"]["source"] in sources
    assert value["q2"]["source"] == "proposal_initial"
    assert value["q3"]["source"] in sources
    for t in ("underground", "street", "pmr"):
        assert value["q4"][t]["source"] in q4_sources
        assert isinstance(value["q4"][t]["n_episodes"], int)
    assert set(_all_sources(value)) <= sources | q4_sources
    assert "proposal" in payload["proposal_ref"].lower()
    assert "D-036" in payload["justification"]


def _all_sources(obj: object) -> list[object]:
    if isinstance(obj, dict):
        out = [obj["source"]] if "source" in obj else []
        for v in obj.values():
            out.extend(_all_sources(v))
        return out
    return []


# --------------------------------------------------------------------------------------
# q4: declared justification and injection rules (D-036 4, m-1, m-2a, m-2b, m-5)
# --------------------------------------------------------------------------------------
def test_q4_rules_are_declared_with_the_sign_seed() -> None:
    steps = _alternating(300)
    obs, inputs = level_inputs({"g": steps})
    payload = niveles_benchmark.compute_group({"g": steps}, obs, inputs)
    rules = payload["value"]["q4_injection_rules"]
    assert rules["out_of_range_sign"]["probability_above_K"] == 0.5
    assert rules["out_of_range_sign"]["sign_seed"] == niveles_benchmark.Q4_SIGN_SEED
    assert isinstance(niveles_benchmark.Q4_SIGN_SEED, int)
    assert "clip" in rules["in_range_unreachable"]["rule"]
    assert rules["in_range_unreachable"]["record_realised_magnitude"] is True
    assert "mean of the four" in rules["k_le_4_all_q4_one"]
    just = payload["value"]["q4_justification"]
    assert "anomaly by definition" in just["why_empirical_q4_not_q2"]
    assert "p99" in just["circularity"]


def test_q4_pmr_segment_below_one_comes_from_pmr_with_k_at_least_five() -> None:
    """m-1: in the PMR the q4 in (0, 1) segment comes only from the PMR with K >= 5."""
    big = [_gs(i, 0, total=10) for i in range(10)]
    small = [_gs(i, 0, total=3) for i in range(10)]
    bundle = {"big": big, "small": small}
    obs, inputs = _q4_inputs(bundle, {"big": "pmr", "small": "pmr"})
    pmr = niveles_benchmark.compute_group(bundle, obs, inputs)["value"]["q4"]["pmr"]
    assert pmr["series_out_of_range_only"] == ["small"]
    assert pmr["series_for_q4_below_one"] == ["big"]


def test_q4_episodes_of_small_k_series_are_declared() -> None:
    """m-5: episodes from series with K <= 4 enter their type's pool and are counted apart."""
    big = _with_q4_faults(20)
    # K = 4: four quiet days at F = 0, then three in-range jumps of 4 slots (0 -> 4 -> 0 -> 4).
    small = [_gs(i, 0, total=4) for i in range(_FAULT_START)]
    for k in range(3):
        small += [_gs(len(small), 4 if k % 2 == 0 else 0, total=4) for _ in range(6)]
    bundle = {"u": big, "x": small}
    obs, inputs = _q4_inputs(bundle, {"u": "underground", "x": "underground"})
    inputs = replace(inputs, q4_max_score=3.0)  # the first 4-slot jump scores 4 >= 3: q4 = 1
    under = niveles_benchmark.compute_group(bundle, obs, inputs)["value"]["q4"]["underground"]
    assert under["n_episodes_from_small_k_series"] >= 1
    assert under["n_episodes_from_small_k_series"] == under["n_episodes"] - 20
    assert under["series_out_of_range_only"] == ["x"]
