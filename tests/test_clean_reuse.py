"""D-038 5: reuse of the replay's clean forecast in the degradation benchmark.

The clean forecast of an origin is reused from the replay only when the setup is identical
(context, model revision, dtype, batch mode) and a seeded sample of origins recomputed in the
benchmark matches the replay within a relative tolerance of 1e-5; otherwise it is recomputed.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from carpark.degrade import clean_reuse as cr

_SETUP = cr.ForecastSetup(
    context_steps=2048, model_revision="abc123", dtype="float32", batch_mode="per_series"
)


def _origins(n: int) -> list[datetime]:
    t0 = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
    return [t0 + i * timedelta(hours=1) for i in range(n)]


def test_setup_mismatches_list_every_differing_field() -> None:
    assert cr.setup_mismatches(_SETUP, _SETUP) == []
    other = cr.ForecastSetup(2048, "def456", "bfloat16", "per_series")
    assert cr.setup_mismatches(_SETUP, other) == ["dtype", "model_revision"]


def test_sample_is_seeded_sorted_and_order_independent() -> None:
    origins = _origins(100)
    a = cr.sample_origins(origins, 10, seed=7)
    b = cr.sample_origins(list(reversed(origins)), 10, seed=7)
    assert a == b and len(a) == 10 and a == sorted(a)
    assert cr.sample_origins(origins, 10, seed=8) != a
    assert cr.sample_origins(origins[:5], 10, seed=7) == origins[:5]
    with pytest.raises(ValueError, match=">= 1"):
        cr.sample_origins(origins, 0, seed=7)


@pytest.mark.parametrize(
    ("a", "b", "ok"),
    [
        ([10.0, 20.0], [10.0, 20.0], True),
        ([10.0, 20.0], [10.0 * (1 + 0.9e-5), 20.0], True),
        ([10.0, 20.0], [10.0 * (1 + 1.1e-5), 20.0], False),
        ([0.0, 1.0], [0.0, 1.0], True),
        ([0.0], [1e-9], False),  # relative: no absolute slack at 0
        ([1.0, 2.0], [1.0], False),  # different length
        ([float("nan")], [float("nan")], False),
    ],
)
def test_forecasts_match_relative_tolerance(a: list[float], b: list[float], ok: bool) -> None:
    assert cr.forecasts_match(a, b) is ok


def test_check_reuse_passes_only_with_same_setup_and_matching_sample() -> None:
    pairs = {("s1", "t1"): ([1.0, 2.0], [1.0, 2.0]), ("s2", "t1"): ([3.0], [3.0])}
    ok = cr.check_clean_reuse(_SETUP, _SETUP, pairs)
    assert ok["reusable"] is True and ok["n_checked"] == 2 and ok["mismatched"] == []

    bad = dict(pairs)
    bad[("s3", "t2")] = ([5.0], [5.1])
    res = cr.check_clean_reuse(_SETUP, _SETUP, bad)
    assert res["reusable"] is False and res["mismatched"] == [["s3", "t2"]]
    assert res["max_relative_difference"] == pytest.approx(0.1 / 5.1)

    other = cr.ForecastSetup(1024, "abc123", "float32", "per_series")
    res2 = cr.check_clean_reuse(_SETUP, other, pairs)
    assert res2["reusable"] is False and res2["setup_mismatches"] == ["context_steps"]

    assert cr.check_clean_reuse(_SETUP, _SETUP, {})["reusable"] is False  # nothing checked


def test_declaration() -> None:
    d = cr.clean_reuse_declaration()
    assert d["rtol"] == 1e-5
    assert d["identical_setup_fields"] == ["batch_mode", "context_steps", "dtype", "model_revision"]
    assert "recomputed" in d["on_failure"]
    assert d["sample_size"] == cr.REUSE_SAMPLE_SIZE == 33
    assert d["sample_seed"] == cr.REUSE_SAMPLE_SEED == 20261219
    assert "pending" not in d["sample_size_note"]
    assert d["ref"].startswith("D-038 5")


def test_reuse_sample_is_drawn_from_the_v_origins_and_is_deterministic() -> None:
    from carpark.degrade.vulnerability import v_estimation_origins

    sample = cr.reuse_sample()
    assert len(sample) == cr.REUSE_SAMPLE_SIZE
    assert set(sample) <= set(v_estimation_origins())
    assert sample == sorted(sample) == cr.reuse_sample()
    # A different seed draws a different sample (the seed is what fixes it).
    assert cr.sample_origins(v_estimation_origins(), 33, seed=1) != sample
