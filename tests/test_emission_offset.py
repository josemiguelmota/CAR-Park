"""D-030: the prediction emission offset lives in periods.yaml and has one accessor.

Predictions are emitted once per 5-minute step, ``offset`` after the step start (PROVISIONAL 90 s
until the protocol of 2026-12-20). ``carpark.data.periods`` is the only place that reads it.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from carpark.data.periods import (
    default_periods_path,
    emission_instant,
    emission_offset,
    emission_schedule,
    load_periods,
)

_STEP = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)


def _yaml_with(tmp_path: Path, line: str | None) -> Path:
    """Copy the committed periods.yaml replacing the offset line by ``line`` (None = drop it)."""
    src = default_periods_path().read_text(encoding="utf-8").splitlines()
    out = [ln for ln in src if not ln.startswith("prediction_emission_offset_s:")]
    if line is not None:
        out.append(line)
    p = tmp_path / "periods.yaml"
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return p


def test_committed_offset_is_90_seconds() -> None:
    """D-030: the author's provisional value is 90 s (:x1:30 and :x6:30 UTC)."""
    assert emission_offset() == timedelta(seconds=90)


def test_emission_instant_is_step_plus_offset() -> None:
    assert emission_instant(_STEP) == datetime(2026, 12, 8, 10, 1, 30, tzinfo=UTC)
    assert emission_instant(_STEP + timedelta(minutes=5)) == datetime(
        2026, 12, 8, 10, 6, 30, tzinfo=UTC
    )


def test_emission_instant_rejects_unaligned_or_naive_step() -> None:
    with pytest.raises(ValueError, match="grid step"):
        emission_instant(_STEP + timedelta(seconds=30))
    with pytest.raises(ValueError, match="timezone-aware"):
        emission_instant(datetime(2026, 12, 8, 10, 0))  # noqa: DTZ001


def test_emission_schedule_covers_instants_inside_window() -> None:
    """Steps whose emission instant lies in [t_start, t_end] (both inclusive)."""
    sched = emission_schedule(_STEP, _STEP + timedelta(minutes=11, seconds=30))
    assert [s for s, _ in sched] == [_STEP + timedelta(minutes=5 * i) for i in range(3)]
    assert all(t == s + timedelta(seconds=90) for s, t in sched)
    # A window that starts after 10:01:30 skips the 10:00 step.
    later = emission_schedule(_STEP + timedelta(minutes=2), _STEP + timedelta(minutes=10))
    assert [s for s, _ in later] == [_STEP + timedelta(minutes=5)]
    # Empty when the window holds no emission instant.
    assert emission_schedule(_STEP, _STEP + timedelta(seconds=60)) == []


def test_accessor_reads_a_custom_file(tmp_path: Path) -> None:
    p = _yaml_with(tmp_path, "prediction_emission_offset_s: 30")
    assert emission_offset(p) == timedelta(seconds=30)
    assert emission_instant(_STEP, path=p) == _STEP + timedelta(seconds=30)


@pytest.mark.parametrize("value", ["0", "300", "-5", "450", "90.5", "true", '"90"', "null"])
def test_invalid_offsets_are_rejected(tmp_path: Path, value: str) -> None:
    p = _yaml_with(tmp_path, f"prediction_emission_offset_s: {value}")
    with pytest.raises(ValueError, match="prediction_emission_offset_s"):
        emission_offset(p)


@pytest.mark.parametrize("value", [1, 299])
def test_offset_bounds_are_open_interval(tmp_path: Path, value: int) -> None:
    p = _yaml_with(tmp_path, f"prediction_emission_offset_s: {value}")
    assert emission_offset(p) == timedelta(seconds=value)


def test_missing_offset_fails_loudly(tmp_path: Path) -> None:
    p = _yaml_with(tmp_path, None)
    with pytest.raises(ValueError, match="prediction_emission_offset_s"):
        emission_offset(p)
    # The boundaries loader is unaffected by the new key (D-016 schema intact).
    load_periods(p)
