"""Tests for the special-day calendar loader (D-018)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from carpark.data.calendar import CalendarEntry, load_calendar


def test_load_default_calendar_skeleton() -> None:
    """The committed calendar.yaml loads; every entry is unverified for now (D-018)."""
    entries = load_calendar()
    assert all(isinstance(e, CalendarEntry) for e in entries)
    days = {e.day for e in entries}
    # The named public holidays and the Cabalgata are present.
    assert date(2026, 12, 7) in days
    assert date(2026, 12, 8) in days
    assert date(2026, 12, 25) in days
    assert date(2027, 1, 1) in days
    assert date(2027, 1, 6) in days
    assert date(2027, 1, 5) in days  # Cabalgata (event)
    # Skeleton: nothing is verified yet.
    assert all(e.verified is False for e in entries)
    categories = {e.category for e in entries}
    assert "holiday" in categories
    assert "event" in categories


def test_bad_date_fails(tmp_path: Path) -> None:
    bad = tmp_path / "calendar.yaml"
    bad.write_text(
        'holidays:\n  - date: "not-a-date"\n    name: "X"\n    verified: false\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        load_calendar(bad)


def test_non_bool_verified_fails(tmp_path: Path) -> None:
    bad = tmp_path / "calendar.yaml"
    bad.write_text(
        "holidays:\n  - date: 2027-01-01\n    name: X\n    verified: maybe\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="verified"):
        load_calendar(bad)


def test_empty_sections_ok(tmp_path: Path) -> None:
    empty = tmp_path / "calendar.yaml"
    empty.write_text("holidays: []\nevents: []\n", encoding="utf-8")
    assert load_calendar(empty) == []
