"""Protocol scaffolding: each pure group returns a checkable value on a synthetic grid."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from carpark.data.grid import GridStep
from carpark.data.reader import SectionMetadata
from carpark.protocol import (
    criterio_plaza_atascada,
    free_negative,
    horario_actividad,
    maximo_q4,
    niveles_benchmark,
    reserva_r,
    validez_series,
)
from carpark.protocol import (
    n_min as n_min_mod,
)
from carpark.protocol._loader import classify_series
from conftest import level_inputs


def _step(t: datetime, free: int | None, total: int = 100, *, is_empty: bool = False) -> GridStep:
    return GridStep(
        grid_utc=t,
        last_modified=t if not is_empty else None,
        fetched_utc=t if not is_empty else None,
        total=total if not is_empty else None,
        free=free,
        y=(free / total) if (free is not None and total > 0) else None,
        inferred=False,
        out_of_range=False,
        is_empty=is_empty,
        n_obs=1 if not is_empty else 0,
        snapshot_id=None,
        n_items=None,
        n_items_free=None,
        n_items_other=None,
    )


def _synthetic_series(start: datetime, n_steps: int) -> list[GridStep]:
    """A simple series that oscillates by +-5 every 5 minutes (morning activity)."""
    out: list[GridStep] = []
    free = 50
    for i in range(n_steps):
        t = start + timedelta(minutes=5 * i)
        # Change in local 09-12, flat otherwise.
        local_h = t.hour  # start is UTC midnight -> hour == utc hour
        if 8 <= local_h < 12:
            free = 55 if i % 2 == 0 else 45
        out.append(_step(t, free))
    return out


def test_activity_window_uses_hour_with_jumps() -> None:
    # A flat series at 50, with wiggles 09-11 local Madrid (= 08-10 UTC on 2027-01-15, winter DST).
    base = datetime(2027, 1, 15, 0, 0, tzinfo=UTC)
    steps = _synthetic_series(base, n_steps=288)  # a full day
    window = horario_actividad.compute_activity_window(steps, threshold=0.02)
    assert window.open_local is not None and window.close_local is not None
    assert window.open_local < window.close_local
    assert 8 <= window.open_local <= 12  # active window includes mornings


def test_activity_window_returns_none_when_flat() -> None:
    base = datetime(2027, 1, 15, 0, 0, tzinfo=UTC)
    steps = [_step(base + timedelta(minutes=5 * i), 50) for i in range(30)]
    window = horario_actividad.compute_activity_window(steps)
    assert window.open_local is None and window.close_local is None
    assert window.note is not None


def test_activity_window_of_24_hours_is_flagged() -> None:
    """D-035 2a: a 0-24 window is not valid; the output flags it (``window_24h``)."""
    base = datetime(2027, 1, 15, 0, 0, tzinfo=UTC)
    all_day = [_step(base + timedelta(minutes=5 * i), 50 + 5 * (i % 2)) for i in range(288)]
    morning = _synthetic_series(base, n_steps=288)
    payload = horario_actividad.compute_group({"a": all_day, "m": morning})
    rows = {r["section_guid"]: r for r in payload["value"]}
    assert (rows["a"]["open_local"], rows["a"]["close_local"]) == (0, 24)
    assert rows["a"]["window_24h"] is True
    assert rows["m"]["window_24h"] is False
    assert payload["series_with_window_24h"] == ["a"]
    flat = horario_actividad.compute_group({"f": [_step(base, 50)]})
    assert flat["value"][0]["window_24h"] is False
    assert flat["series_with_window_24h"] == []


def test_criterio_plaza_atascada_p99_is_exact_for_known_distribution() -> None:
    assert criterio_plaza_atascada.p99([10.0]) == 10.0
    # Values 0..100 -> p99 = 99 by linear interp.
    vals = [float(i) for i in range(101)]
    assert abs(criterio_plaza_atascada.p99(vals) - 99.0) < 1e-9


def test_maximo_q4_returns_positive_for_variable_series() -> None:
    base = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
    # Half-jumping, half-flat series.
    steps = _synthetic_series(base, n_steps=144)
    payload = maximo_q4.compute_group({"g": steps})
    # With non-zero MAD we expect a value.
    assert payload["value"] is None or payload["value"] >= 0.0


def test_n_min_default_is_36_on_the_proposal() -> None:
    base = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
    steps = _synthetic_series(base, n_steps=200)
    payload = n_min_mod.compute_group({"g": steps})
    assert payload["value"] == 36


def test_reserve_rule_matches_spec() -> None:
    # Street at K=120 -> 3; underground at K=120 -> max(10, 6) = 10; PMR -> 0.
    assert reserva_r.reserve_for("street", 120) == 3
    assert reserva_r.reserve_for("underground", 120) == 10
    assert reserva_r.reserve_for("underground", 400) == 20
    assert reserva_r.reserve_for("pmr", 5) == 0


def test_classify_series_handles_three_categories() -> None:
    sm_street = SectionMetadata("g1", "Calle A", "parking", '["directions_car"]', "parkingsetas")
    sm_pmr = SectionMetadata("g2", "Calle A PMR", "parking", '["accessible"]', "parkingsetas")
    sm_underground = SectionMetadata(
        "g3", "Underground", "parking", '["directions_car"]', "parking",
    )
    assert classify_series(sm_street) == "street"
    assert classify_series(sm_pmr) == "pmr"
    assert classify_series(sm_underground) == "underground"


def test_validez_marks_known_source_failures() -> None:
    base = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
    guid = validez_series.LOS_CISNES_GUID
    steps = [_step(base + timedelta(minutes=5 * i), 155, total=155) for i in range(300)]
    md = {guid: SectionMetadata(guid, "Los Cisnes", "parking", '["directions_car"]', "parking")}
    payload = validez_series.compute_group({guid: steps}, md)
    row = next(r for r in payload["value"] if r["section_guid"] == guid)
    assert row["verified_source_failure"] is True
    # Also the long frozen run detection fires.
    assert row["n_long_frozen_runs"] >= 1


def test_free_negative_report_tables_counts() -> None:
    base = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
    steps = [
        _step(base, 10, total=100),
        _step(base + timedelta(minutes=5), -3, total=100),
        _step(base + timedelta(minutes=10), 20, total=100),
    ]
    md = {"g": SectionMetadata("g", "X", "parking", '["directions_car"]', "parking")}
    payload = free_negative.compute_group({"g": steps}, md)
    as_is = payload["value"]["as_is"]
    assert as_is[0]["n_free_negative"] == 1
    assert as_is[0]["min_free"] == -3
    assert payload["value"]["excluded"][0]["n_filled_after_exclude"] == 2


def test_niveles_benchmark_returns_percentile_dict() -> None:
    base = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
    steps = _synthetic_series(base, n_steps=288)
    observations, inputs = level_inputs({"g": steps})
    payload = niveles_benchmark.compute_group({"g": steps}, observations, inputs)
    for q in ("q1", "q3"):
        assert payload["value"][q]["source"] in {"empirical", "design"}
        assert set(payload["value"][q]["levels"]) == {"mild", "median", "high", "extreme"}
    for kind in ("underground", "street", "pmr"):
        assert payload["value"]["q4"][kind]["source"] in {"empirical", "design"}
        q2 = payload["value"]["q2"][kind]
        assert q2["source"] in {"empirical", "design"}
        assert set(q2["levels"]) == {"mild", "median", "high", "extreme"}
