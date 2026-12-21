"""Tests for the study-period loader (D-016)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from carpark.data import reader as reader_mod
from carpark.data.periods import load_periods, resolve_until

_VALID = """\
timezone: Europe/Madrid
periods:
  development_end:
    madrid: "2026-12-19T00:00:00"
    utc: "2026-12-18T23:00:00Z"
  protocol_b_start:
    madrid: "2027-01-08T00:00:00"
    utc: "2027-01-07T23:00:00Z"
  v_origins_end:
    madrid: "2027-01-08T00:00:00"
    utc: "2027-01-07T23:00:00Z"
  evidence_start:
    madrid: "2027-01-08T00:00:00"
    utc: "2027-01-07T23:00:00Z"
  live_start:
    madrid: "2027-01-31T00:00:00"
    utc: "2027-01-30T23:00:00Z"
  embargo_start:
    madrid: "2027-02-16T00:00:00"
    utc: "2027-02-15T23:00:00Z"
  embargo_end:
    madrid: "2027-02-23T00:00:00"
    utc: "2027-02-22T23:00:00Z"
"""


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "periods.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_default_periods_file() -> None:
    """The committed periods.yaml loads and has the documented UTC boundaries.

    development_end = 2026-12-19T00:00 Madrid (D-033; was 2026-12-20T00:00 under D-016).
    """
    periods = load_periods()
    assert periods.development_end == datetime(2026, 12, 18, 23, 0, tzinfo=UTC)
    # D-052 B1 / D-053: protocol B, the end of the v origins (exclusive) and the H2/H3 evidence
    # all start at 2027-01-08T00:00 Madrid.
    assert periods.protocol_b_start == datetime(2027, 1, 7, 23, 0, tzinfo=UTC)
    assert periods.v_origins_end == datetime(2027, 1, 7, 23, 0, tzinfo=UTC)
    assert periods.evidence_start == datetime(2027, 1, 7, 23, 0, tzinfo=UTC)
    assert periods.live_start == datetime(2027, 1, 30, 23, 0, tzinfo=UTC)
    assert periods.embargo_start == datetime(2027, 2, 15, 23, 0, tzinfo=UTC)
    assert periods.embargo_end == datetime(2027, 2, 22, 23, 0, tzinfo=UTC)


def test_periods_embargo_matches_reader_constants() -> None:
    """periods.yaml and the reader's embargo window are the same instants (single truth)."""
    periods = load_periods()
    assert periods.embargo_start == reader_mod._EMBARGO_START.astimezone(UTC)
    assert periods.embargo_end == reader_mod._EMBARGO_END.astimezone(UTC)


def test_load_valid_from_tmp(tmp_path: Path) -> None:
    periods = load_periods(_write(tmp_path, _VALID))
    assert periods.get("development_end") == datetime(2026, 12, 18, 23, 0, tzinfo=UTC)


def test_missing_field_fails(tmp_path: Path) -> None:
    text = _VALID.replace(
        '  development_end:\n    madrid: "2026-12-19T00:00:00"\n    utc: "2026-12-18T23:00:00Z"\n',
        "",
    )
    with pytest.raises(ValueError, match="development_end"):
        load_periods(_write(tmp_path, text))


def test_madrid_utc_mismatch_fails(tmp_path: Path) -> None:
    text = _VALID.replace('utc: "2026-12-18T23:00:00Z"', 'utc: "2026-12-18T22:00:00Z"')
    with pytest.raises(ValueError, match="mismatch"):
        load_periods(_write(tmp_path, text))


def test_non_increasing_boundaries_fail(tmp_path: Path) -> None:
    # Make protocol_b_start precede development_end.
    text = _VALID.replace(
        '  protocol_b_start:\n    madrid: "2027-01-08T00:00:00"\n    utc: "2027-01-07T23:00:00Z"',
        '  protocol_b_start:\n    madrid: "2026-12-01T00:00:00"\n    utc: "2026-11-30T23:00:00Z"',
    )
    with pytest.raises(ValueError, match="strictly increase"):
        load_periods(_write(tmp_path, text))


def test_resolve_until_cli_overrides() -> None:
    dt, source = resolve_until("2026-12-10T00:00:00Z")
    assert dt == datetime(2026, 12, 10, 0, 0, tzinfo=UTC)
    assert source == "cli"


def test_resolve_until_defaults_to_period() -> None:
    dt, source = resolve_until(None, field="development_end")
    assert dt == datetime(2026, 12, 18, 23, 0, tzinfo=UTC)
    assert source == "periods.yaml:development_end"


@pytest.mark.parametrize("key", ["v_origins_end", "evidence_start"])
def test_missing_v_or_evidence_boundary_fails(tmp_path: Path, key: str) -> None:
    block = f'  {key}:\n    madrid: "2027-01-08T00:00:00"\n    utc: "2027-01-07T23:00:00Z"\n'
    assert block in _VALID
    with pytest.raises(ValueError, match=key):
        load_periods(_write(tmp_path, _VALID.replace(block, "")))


def test_evidence_before_end_of_v_origins_fails(tmp_path: Path) -> None:
    """The H2/H3 evidence must not overlap the origins that estimate v (D-038 1)."""
    text = _VALID.replace(
        '  evidence_start:\n    madrid: "2027-01-08T00:00:00"\n    utc: "2027-01-07T23:00:00Z"',
        '  evidence_start:\n    madrid: "2027-01-07T00:00:00"\n    utc: "2027-01-06T23:00:00Z"',
    )
    with pytest.raises(ValueError, match="evidence_start"):
        load_periods(_write(tmp_path, text))


def test_emission_offset_comment_is_registered() -> None:
    """D-053 (M-3): the 90 s emission instant is registered, no longer PROVISIONAL."""
    from carpark.data.periods import default_periods_path

    text = default_periods_path().read_text(encoding="utf-8")
    assert "PROVISIONAL" not in text
    assert "D-052" in text and "D-042" in text
