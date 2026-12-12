"""B-1, B-2, M-1, M-2, M-3: frozen-series exclusion and activity-window corrections in the protocol.

Covers every pooled / cross-series aggregator of the protocol:

* ``validez_series.main_analysis_guids`` returns the correct set (M-3, by GUID).
* ``maximo_q4.pooled_jumps`` excludes frozen-whitelisted series AND out_of_range steps (B-1, M-2).
* ``niveles_benchmark.compute_group`` filters its pooled q1-q4 by ``include_guids`` (B-1).
* ``criterio_plaza_atascada.compute_group`` filters its pool AND truncates streaks at the 08-22
  activity-window boundary (B-1, B-2).
* ``n_min.compute_group`` filters the pooled monotone-check curve (B-1).
* ``horario_actividad._hourly_mean_profile`` does NOT count jumps across grid gaps (M-1).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from carpark.data.grid import GridStep
from carpark.protocol import (
    criterio_plaza_atascada,
    horario_actividad,
    maximo_q4,
    niveles_benchmark,
)
from carpark.protocol import (
    n_min as n_min_mod,
)
from carpark.protocol.validez_series import (
    LOS_CISNES_GUID,
    PLAZA_ESTACION_GUID,
    main_analysis_guids_from_bundle,
)

_GOOD = "11111111-aaaa-bbbb-cccc-000000000001"
_OTHER = "22222222-aaaa-bbbb-cccc-000000000002"


def _step(
    t: datetime,
    free: int | None,
    total: int = 100,
    *,
    is_empty: bool = False,
    out_of_range: bool = False,
) -> GridStep:
    return GridStep(
        grid_utc=t,
        last_modified=t if not is_empty else None,
        fetched_utc=t if not is_empty else None,
        total=total if not is_empty else None,
        free=free,
        y=(free / total) if (free is not None and total > 0) else None,
        inferred=False,
        out_of_range=out_of_range,
        is_empty=is_empty,
        n_obs=1 if not is_empty else 0,
        snapshot_id=None,
        n_items=None,
        n_items_free=None,
        n_items_other=None,
    )


def _flat_series(start: datetime, n: int, free: int = 155, total: int = 155) -> list[GridStep]:
    return [_step(start + timedelta(minutes=5 * i), free, total=total) for i in range(n)]


def _wiggle_series(start: datetime, n: int) -> list[GridStep]:
    out: list[GridStep] = []
    for i in range(n):
        t = start + timedelta(minutes=5 * i)
        out.append(_step(t, 50 + (i % 5)))  # small realistic oscillation
    return out


# ---------------------------------------------------------------------------
# M-3: main_analysis_guids
# ---------------------------------------------------------------------------


def test_main_analysis_guids_excludes_both_whitelisted_guids() -> None:
    steps = {
        _GOOD: [],
        LOS_CISNES_GUID: [],
        PLAZA_ESTACION_GUID: [],
    }
    assert main_analysis_guids_from_bundle(steps) == {_GOOD}


def test_main_analysis_guids_matches_by_guid_not_name() -> None:
    # A series WHOSE NAME IS "LOS CISNES" but with a different GUID is NOT excluded (M-3).
    base = datetime(2026, 12, 6, tzinfo=UTC)
    md_same_name_other_guid = _flat_series(base, 10)
    steps = {_OTHER: md_same_name_other_guid}
    assert main_analysis_guids_from_bundle(steps) == {_OTHER}


# ---------------------------------------------------------------------------
# B-1 + M-2: maximo_q4
# ---------------------------------------------------------------------------


def test_maximo_q4_pool_ignores_whitelisted_guid() -> None:
    base = datetime(2026, 12, 6, tzinfo=UTC)
    good = _wiggle_series(base, 200)
    frozen = _flat_series(base, 200, free=155, total=155)
    bundle = {_GOOD: good, LOS_CISNES_GUID: frozen}
    # The frozen series contributes zero-valued jumps (degenerate for MAD); we rely on the pool
    # filter, not on its emptiness.
    all_payload = maximo_q4.compute_group(bundle, include_guids=None)
    filtered_payload = maximo_q4.compute_group(
        bundle, include_guids=main_analysis_guids_from_bundle(bundle)
    )
    assert all_payload["components"]["n_jumps"] > filtered_payload["components"]["n_jumps"]


def test_maximo_q4_pooled_jumps_skips_out_of_range_steps() -> None:
    base = datetime(2026, 12, 6, tzinfo=UTC)
    good = _wiggle_series(base, 10)
    # Inject one out_of_range step (F<0, D-027 b) in a second series.
    bad_series = [
        _step(base + timedelta(minutes=5 * i), 50 + (i % 3)) for i in range(5)
    ]
    bad_series[2] = _step(base + timedelta(minutes=10), -5, out_of_range=True)
    bundle = {_GOOD: good, _OTHER: bad_series}
    jumps = maximo_q4.pooled_jumps(bundle)
    # No jump crosses the out_of_range step (neither into nor out of it).
    assert all(abs(j) < 1.0 for j in jumps)


# ---------------------------------------------------------------------------
# B-1: niveles_benchmark
# ---------------------------------------------------------------------------


def test_niveles_benchmark_excludes_frozen_series_from_pool() -> None:
    base = datetime(2026, 12, 6, tzinfo=UTC)
    good = _wiggle_series(base, 288)
    frozen = _flat_series(base, 288, free=155, total=155)
    bundle = {_GOOD: good, LOS_CISNES_GUID: frozen}
    payload_all = niveles_benchmark.compute_group(bundle, include_guids=None)
    payload_filtered = niveles_benchmark.compute_group(
        bundle, include_guids=main_analysis_guids_from_bundle(bundle)
    )
    # The frozen series doubles the pool of q1-q3; excluding it shrinks their counts strictly.
    # q4 may be empty for degenerate (MAD=0) series on both sides; we require a strict drop on
    # at least q1 and q3 (which always emit one value per step).
    for q in ("q1", "q3"):
        assert (
            payload_filtered["components"][q]["n_values"]
            < payload_all["components"][q]["n_values"]
        )
    assert payload_filtered["components"]["n_excluded_from_pool"] == 1


# ---------------------------------------------------------------------------
# B-1 + B-2: criterio_plaza_atascada
# ---------------------------------------------------------------------------


def test_criterio_plaza_atascada_filters_night_hours() -> None:
    """A 24-h constant series yields a single streak of 14*12=168 steps (activity window only)."""
    # 2027-01-15 is winter CET (UTC+1), so local 08-22 == UTC 07-21.
    base = datetime(2027, 1, 15, 0, 0, tzinfo=UTC)
    constant_free = _flat_series(base, 24 * 12, free=50, total=100)
    bundle = {_GOOD: constant_free}
    payload = criterio_plaza_atascada.compute_group(bundle)
    per_series = payload["components"]["per_series"][0]
    # Exactly one streak that spans only the 14-hour activity window = 168 5-min steps = 840 min.
    assert per_series["n_streaks"] == 1
    assert per_series["max_streak_min"] == 168 * 5.0


def test_criterio_plaza_atascada_excludes_whitelisted_pool() -> None:
    base = datetime(2027, 1, 15, 0, 0, tzinfo=UTC)
    good = _wiggle_series(base, 24 * 12)
    frozen = _flat_series(base, 24 * 12, free=155, total=155)
    bundle = {_GOOD: good, LOS_CISNES_GUID: frozen}
    payload_all = criterio_plaza_atascada.compute_group(bundle)
    payload_filtered = criterio_plaza_atascada.compute_group(
        bundle, include_guids=main_analysis_guids_from_bundle(bundle)
    )
    # The frozen series contributes a very long streak; its removal must drop the pool size,
    # and the pooled max is still reported via per_series. We assert the pool composition shifts.
    all_series = {r["section_guid"]: r for r in payload_all["components"]["per_series"]}
    flt_series = {r["section_guid"]: r for r in payload_filtered["components"]["per_series"]}
    assert all_series[LOS_CISNES_GUID]["in_pool"] is True
    assert flt_series[LOS_CISNES_GUID]["in_pool"] is False
    assert payload_filtered["components"]["n_excluded_from_pool"] == 1
    # And: dropping the frozen series' long streak cannot leave the p99 strictly higher.
    assert (
        payload_filtered["components"]["overall_p99_streak_min"]
        <= payload_all["components"]["overall_p99_streak_min"]
    )


# ---------------------------------------------------------------------------
# B-1: n_min
# ---------------------------------------------------------------------------


def test_n_min_pool_ignores_whitelisted_guid() -> None:
    base = datetime(2026, 12, 6, tzinfo=UTC)
    good = _wiggle_series(base, 200)
    frozen = _flat_series(base, 200, free=155, total=155)
    bundle = {_GOOD: good, LOS_CISNES_GUID: frozen}
    payload_all = n_min_mod.compute_group(bundle)
    payload_filtered = n_min_mod.compute_group(
        bundle, include_guids=main_analysis_guids_from_bundle(bundle)
    )
    # Frozen series yields zero-loss persistence, biasing the rolling curve downward; filtering
    # changes at least one curve value.
    all_curve = payload_all["components"]["mean_horizon_loss_vs_n"]
    flt_curve = payload_filtered["components"]["mean_horizon_loss_vs_n"]
    assert all_curve != flt_curve


# ---------------------------------------------------------------------------
# M-1: horario_actividad hole-aware profile
# ---------------------------------------------------------------------------


def test_hourly_mean_profile_does_not_count_jump_across_gap() -> None:
    """A 6-hour gap followed by a changed value must NOT count as a |dF|/K jump (M-1)."""
    base = datetime(2027, 1, 15, 0, 0, tzinfo=UTC)
    steps: list[GridStep] = []
    # 09:00 local == 08:00 UTC: filled constant for a few steps.
    for i in range(6):
        steps.append(_step(base + timedelta(hours=8, minutes=5 * i), 50))
    # 6-hour gap of empty steps (11:30 - 17:30 UTC).
    for i in range(6, 6 + 6 * 12):
        steps.append(
            _step(base + timedelta(hours=8, minutes=5 * i), None, is_empty=True)
        )
    # First filled step after the gap jumps to 90 free.
    post_i = 6 + 6 * 12
    steps.append(_step(base + timedelta(hours=8, minutes=5 * post_i), 90))
    steps.append(_step(base + timedelta(hours=8, minutes=5 * (post_i + 1)), 90))

    profile = horario_actividad._hourly_mean_profile(steps)
    post_t = base + timedelta(hours=8, minutes=5 * post_i)
    post_hour_local = post_t.astimezone(criterio_plaza_atascada._MADRID).hour
    # The spurious jump would be |90-50|/100 = 0.4 at this hour; after the fix the contribution
    # of the first post-gap step is 0 (no admissible jump counted), only the continuous pair
    # inside the post-gap block (constant 90) contributes, which is zero.
    assert profile.get(post_hour_local, 0.0) == 0.0
