"""D-038 in the ``niveles_benchmark`` protocol output.

* 1: the v estimation window, the freeze, LOLO/LOTO, the H2/H3 scope and the bootstrap block;
* 2-3: additivity in D and the corrected 'large interaction' rule in ``combined_faults``;
* 5: the check of the reuse of the replay's clean forecast;
* 6: the origin seed is declared as fixed before seeing results;
* minor: the q4 design entries no longer say "the proposal's initial levels".
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

from carpark.data.grid import GRID_STEP, GridStep
from carpark.degrade import origins
from carpark.protocol import niveles_benchmark as nb
from conftest import level_inputs

_START = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)


def _gs(i: int, free: int, total: int = 100) -> GridStep:
    t = _START + i * GRID_STEP
    lm = t + timedelta(seconds=6)
    return GridStep(
        grid_utc=t, last_modified=lm, fetched_utc=lm + timedelta(seconds=2), total=total,
        free=free, y=free / total, inferred=False, out_of_range=False,
        is_empty=False, n_obs=1, snapshot_id=i,
    )


def _payload(types: dict[str, str]) -> dict[str, Any]:
    steps = [_gs(i, 50 + (i % 3)) for i in range(2 * 288)]
    bundle = {g: steps for g in types}
    obs, inputs = level_inputs(bundle, q4_max_score=5.0)
    return nb.compute_group(bundle, obs, replace(inputs, type_by_guid=types))


def test_v_estimation_is_declared() -> None:
    value = _payload({"u": "underground"})["value"]
    v = value["v_estimation"]
    assert v["origins_to_local_exclusive"] == "2027-01-08T00:00:00+01:00"
    assert v["h2_h3_scope"]["evidence_from_local"] == "2027-01-08T00:00:00+01:00"
    assert v["bootstrap"]["min_block_days"] == 1
    assert "D-038 1" in value["benchmark_origins"]["periods"]
    assert "2027-01-08" in value["benchmark_origins"]["periods"]


def test_combined_faults_carry_the_d038_rule_and_additivity_in_d() -> None:
    crit = _payload({"u": "underground"})["value"]["combined_faults"]["interaction"]
    assert "|v_a| + |v_b|" in crit["large_rule"]
    assert "Delta_NI / 2" in crit["absolute_floor"]
    assert "any pair" in crit["trigger"]
    assert "I_D" in crit["additivity_in_d"]["definition"]
    assert "(v_a + v_b) AND" not in crit["large_rule"]  # the D-037 wording is gone


def test_clean_forecast_reuse_is_declared() -> None:
    reuse = _payload({"u": "underground"})["value"]["clean_forecast_reuse"]
    assert reuse["rtol"] == 1e-5
    assert set(reuse["identical_setup_fields"]) == {
        "context_steps", "model_revision", "dtype", "batch_mode",
    }


def test_origin_seed_is_declared_fixed_before_results_and_clustered_by_day() -> None:
    rule = origins.origins_rule()
    assert rule["seed"] == 20261219
    assert "fixed before seeing any result" in rule["seed_note"]
    assert "stratified" not in rule["rule"]
    assert "cluster" in rule["rule"]


def test_q4_design_fitting_rule_does_not_say_proposal_levels() -> None:
    value = _payload({"s": "street", "p": "pmr"})["value"]
    for kind in ("street", "pmr"):
        entry = value["q4"][kind]
        assert entry["source"] == "design"
        assert "proposal's initial levels" not in entry["fitting_rule"]
        assert "design levels (source design, D-037 0)" in entry["fitting_rule"]
    # q1 and q3 keep the proposal wording (their default is the proposal's levels).
    assert "proposal's initial levels" in value["q3"]["fitting_rule"]
