"""Tests for the special-day calendar loader (D-018)."""

from __future__ import annotations

from datetime import date
from itertools import pairwise
from pathlib import Path

import pytest

from carpark.data.calendar import CalendarEntry, load_calendar


def test_load_default_calendar() -> None:
    """The committed calendar.yaml loads and the named days are present (D-018)."""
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
    categories = {e.category for e in entries}
    assert categories == {"holiday", "local_holiday", "school_holiday", "event"}


def test_verified_entries_have_official_source() -> None:
    """Every verified entry carries an authority and a URL; unverified ones explain why."""
    entries = load_calendar()
    for e in entries:
        if e.verified:
            assert e.source and e.source_url, e
            assert e.source_url.startswith("https://"), e
        else:
            assert e.note, f"unverified entry without a note: {e}"
    # The Andalusian public holidays and the Jerez local holidays are verified in BOJA.
    boja = {e.day for e in entries if e.category in ("holiday", "local_holiday")}
    verified_boja = {
        e.day for e in entries if e.category in ("holiday", "local_holiday") and e.verified
    }
    assert boja == verified_boja
    assert date(2027, 4, 26) in verified_boja and date(2027, 9, 24) in verified_boja


def test_ranges_expand_one_entry_per_day() -> None:
    """Christmas school break 2026-12-23..2027-01-08 (17 days), no gaps or duplicates."""
    school = sorted(e.day for e in load_calendar() if e.category == "school_holiday")
    assert school[0] == date(2026, 12, 23) and school[-1] == date(2027, 1, 8)
    assert len(school) == 17 == len(set(school))
    assert all((b - a).days == 1 for a, b in pairwise(school))


def test_verified_without_url_fails(tmp_path: Path) -> None:
    bad = tmp_path / "calendar.yaml"
    bad.write_text(
        "holidays:\n  - date: 2027-01-01\n    name: X\n    verified: true\n    source: BOJA\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="source_url"):
        load_calendar(bad)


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


_AUTHOR_NOTE = "stated by the author (local knowledge), 2026-12-19; official programme pending"


def test_cabalgata_and_carnaval_stated_by_the_author() -> None:
    """Author, 19 Dec 2026: Cabalgata on 5 Jan 2027 at 16:00 local; Carnaval de Jerez 4-14 Feb
    2027. Unverified (no official programme yet); the source is the author."""
    entries = load_calendar()
    (cabalgata,) = [e for e in entries if e.name == "Cabalgata de Reyes"]
    assert cabalgata.day == date(2027, 1, 5) and cabalgata.category == "event"
    assert cabalgata.source == "author" and not cabalgata.verified
    assert cabalgata.note is not None and _AUTHOR_NOTE in cabalgata.note
    assert "16:00" in cabalgata.note  # the schema has no time field: the start time is in the note
    carnaval = sorted(e.day for e in entries if e.name.startswith("Carnaval de Jerez"))
    expected = [date(2027, 2, d) for d in range(4, 15)]
    assert carnaval == expected  # one entry per day, no estimate left over
    for e in entries:
        if e.name.startswith("Carnaval de Jerez"):
            assert e.source == "author" and not e.verified and e.category == "event"
            assert e.note is not None and _AUTHOR_NOTE in e.note
