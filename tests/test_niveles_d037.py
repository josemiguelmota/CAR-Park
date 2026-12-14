"""D-037 0, 1, 3, 6, 7 and m-9 in the benchmark levels output (spec §5; proposal benchmark table).

* 0 (B-1): q4 with fewer than 20 episodes is a DESIGN concretisation (``source: design``), never
  ``proposal_initial``: the proposal gives no figures for anomalies.
* 1 (B-2): the combined faults are the 6 pairs of {q1 consecutive, q2, q3, q4} at the median level,
  with the registered interaction criterion.
* 3: the origins rule of the benchmark is declared with its seed.
* 6: the consecutive-loss magnitude is capped at 120 min (24 steps), not at the q1 window.
* 7: the q3 minimum level is 5 min; the 10-min threshold only defines an episode.
* m-9: the verified-failure count counts series; q4 units per type are declared.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import combinations
from typing import Any

import pytest

from carpark.data.grid import GRID_STEP, GridStep
from carpark.degrade import origins
from carpark.protocol import niveles_benchmark as nb
from conftest import level_inputs

_START = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
_SOURCES = {"proposal_initial", "empirical", "design"}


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


def _with_q4_faults(n_faults: int) -> list[GridStep]:
    steps = [_gs(i, 50) for i in range(4 * 288)]
    for k in range(n_faults):
        free = 56 + k if k % 2 == 0 else 50
        for _ in range(6):
            steps.append(_gs(len(steps), free))
    return steps


def _with_hole_runs(lengths: list[int]) -> list[GridStep]:
    steps: list[GridStep] = []
    for length in lengths:
        for _ in range(3):
            steps.append(_gs(len(steps), 10 + (len(steps) % 2)))
        for _ in range(length):
            steps.append(_hole(len(steps)))
    steps.append(_gs(len(steps), 10))
    return steps


def _payload(bundle: dict[str, list[GridStep]], types: dict[str, str]) -> dict[str, Any]:
    obs, inputs = level_inputs(bundle, q4_max_score=5.0)
    return nb.compute_group(bundle, obs, replace(inputs, type_by_guid=types))


def _all_sources(obj: object) -> list[object]:
    out: list[object] = []
    if isinstance(obj, dict):
        if "source" in obj:
            out.append(obj["source"])
        for v in obj.values():
            out.extend(_all_sources(v))
    return out


# ---------------------------------------------------------------------------- 0 (B-1)
@pytest.mark.parametrize("n_faults", [0, 19, 20])
def test_sources_are_in_the_closed_set_and_q4_is_never_proposal_initial(n_faults: int) -> None:
    steps = _with_q4_faults(n_faults)
    payload = _payload({"u": steps, "s": steps, "p": steps},
                       {"u": "underground", "s": "street", "p": "pmr"})
    value = payload["value"]
    assert set(_all_sources(value)) <= _SOURCES
    for kind in ("underground", "street", "pmr"):
        assert value["q4"][kind]["source"] != "proposal_initial"
        assert value["q4"][kind]["source"] == ("empirical" if n_faults >= 20 else "design")


def test_q4_design_branch_declares_its_reference_and_the_sentence() -> None:
    payload = _payload({"p": _with_q4_faults(3)}, {"p": "pmr"})
    pmr = payload["value"]["q4"]["pmr"]
    assert pmr["source"] == "design"
    assert pmr["design_ref"] == "D-032 7; D-035 1, 6"
    assert pmr["design_note"] == (
        "the proposal gives no figures for anomalies; these are a design concretisation, "
        "declared as such"
    )
    assert "initial_concretisation" not in pmr
    assert pmr["unit"] == "slots"


def test_q4_justification_has_no_contradiction() -> None:
    just = nb.q4_justification()
    text = " ".join(just.values())
    assert "would have to be invented" not in text
    assert "empirical where >= 20 episodes" in text
    assert "design concretisation elsewhere" in text
    assert "would have to be invented" not in (nb.__doc__ or "")
    payload = _payload({"u": _with_q4_faults(2)}, {"u": "underground"})
    assert "would have to be invented" not in payload["justification"]
    assert "proposal_initial" not in str(payload["value"]["q4"])


# ---------------------------------------------------------------------------- 1 (B-2)
def test_combined_faults_are_the_six_pairs_at_the_median_level() -> None:
    singles = ("q1_consecutive", "q2", "q3", "q4")
    assert tuple(combinations(singles, 2)) == nb.COMBINED_FAULTS
    assert len(nb.COMBINED_FAULTS) == 6
    assert nb.COMBINED_FAULT_LEVEL == "median"


def test_combined_faults_are_declared_in_the_output() -> None:
    payload = _payload({"u": _with_q4_faults(0)}, {"u": "underground"})
    spec = payload["value"]["combined_faults"]
    assert spec["pairs"] == [list(p) for p in nb.COMBINED_FAULTS]
    assert spec["level"] == "median"
    assert "same origins" in spec["origins"]
    crit = spec["interaction"]
    assert "I = v_pair - (v_a + v_b)" in crit["definition"]
    assert "95 %" in crit["confidence_interval"]
    assert crit["large_relative_threshold"] == 0.25
    assert crit["min_fraction_of_models"] == 0.5
    assert "maximum" in crit["consequence"]
    assert "overlap" in spec["q1_q3_overlap"]
    assert spec["ref"].startswith("D-037 1")


# ---------------------------------------------------------------------------- 3
def test_benchmark_origins_and_cost_units_are_declared() -> None:
    payload = _payload({"u": _with_q4_faults(0)}, {"u": "underground"})
    bo = payload["value"]["benchmark_origins"]
    assert bo["seed"] == origins.BENCHMARK_ORIGIN_SEED
    assert bo["steps_per_origin"] == 12
    assert bo["n_single_fault_inputs_per_origin"] == 20  # 5 perturbations x 4 levels
    assert bo["n_combined_fault_inputs_per_origin"] == 6
    assert bo["n_perturbed_inputs_per_origin"] == 26
    assert isinstance(bo["n_origins_per_series_in_data_range"], int)
    assert bo["n_origins_per_series_in_data_range"] >= 1


# ---------------------------------------------------------------------------- 6
def test_q1_consecutive_cap_is_120_minutes_not_the_q1_window() -> None:
    from carpark.protocol.niveles_benchmark import percentile_levels

    lengths = [1, 2, 3, 4, 5] * 3 + [12, 13, 20, 30, 40]  # two runs above 24 steps
    steps = _with_hole_runs(lengths)
    obs, inputs = level_inputs({"g": steps})
    cons = nb.compute_group({"g": steps}, obs, inputs)["value"]["q1"]["consecutive_loss"]
    assert nb.Q1_CONSECUTIVE_CAP_STEPS == 24
    assert cons["cap_minutes"] == 120.0
    assert cons["n_episodes_capped"] == 2
    assert cons["levels_steps"] == percentile_levels([float(min(n, 24)) for n in lengths])


# ---------------------------------------------------------------------------- 7
def test_q3_minimum_is_five_minutes_and_the_threshold_only_defines_episodes() -> None:
    steps = _with_hole_runs([2] * 3)
    obs, inputs = level_inputs({"g": steps})
    q3 = nb.compute_group({"g": steps}, obs, inputs)["value"]["q3"]
    assert q3["levels"]["mild"] == 5
    assert q3["minimum_level_minutes"] == 5
    assert q3["episode_threshold_minutes"] == 10.0
    assert "> 10 min by construction" in q3["episode_threshold_note"]


# ---------------------------------------------------------------------------- m-9
def test_verified_failure_count_is_named_as_series() -> None:
    payload = _payload({"u": _with_q4_faults(0)}, {"u": "underground"})
    q2 = payload["value"]["q2"]
    assert "n_verified_source_failure_episodes" not in q2
    assert q2["n_verified_source_failure_series_in_pool"] == 0


def test_q4_units_by_type_are_declared() -> None:
    steps20, steps2 = _with_q4_faults(20), _with_q4_faults(2)
    payload = _payload({"u": steps20, "s": steps2}, {"u": "underground", "s": "street"})
    units = payload["value"]["q4_units_by_type"]
    assert units["underground"] == "abs_dF_over_K"
    assert units["street"] == "slots"
    assert units["pmr"] == "slots"
    assert "per car-park type" in payload["value"]["q4_units_note"]
