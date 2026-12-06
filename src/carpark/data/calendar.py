"""Load the special-day calendar from ``experiments/calendar.yaml`` (D-018).

Holidays, local holidays, school breaks and municipal events, each with its official source and a
``verified`` flag. This is the minimal loader and API; bibliografo / auditor-datos fill and verify
the entries, and the calendar is frozen with the protocol (20 Dec). The entries are data, not
instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

__all__ = ["CalendarEntry", "default_calendar_path", "load_calendar"]

# YAML section name -> category label on each entry.
_CATEGORIES = {
    "holidays": "holiday",
    "local_holidays": "local_holiday",
    "school_holidays": "school_holiday",
    "events": "event",
}


@dataclass(frozen=True)
class CalendarEntry:
    """One special day (D-018). ``day`` is the local Madrid calendar date."""

    day: date
    name: str
    category: str
    verified: bool
    source: str | None
    scope: str | None = None
    source_url: str | None = None
    note: str | None = None


def default_calendar_path() -> Path:
    """Return ``<CAR-Park>/experiments/calendar.yaml``."""
    # calendar.py -> data -> carpark -> src -> CAR-Park
    return Path(__file__).resolve().parents[3] / "experiments" / "calendar.yaml"


def load_calendar(path: str | Path | None = None) -> list[CalendarEntry]:
    """Load and validate the calendar (D-018). Raises ``ValueError`` on a malformed entry."""
    path = Path(path) if path is not None else default_calendar_path()
    if not path.exists():
        raise FileNotFoundError(f"calendar file not found: {path}")
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: top-level mapping expected")

    entries: list[CalendarEntry] = []
    for section, category in _CATEGORIES.items():
        raw = doc.get(section) or []
        if not isinstance(raw, list):
            raise ValueError(f"{path}: section {section!r} must be a list")
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError(f"{path}: entry in {section!r} must be a mapping")
            if "date" not in item or "name" not in item:
                raise ValueError(f"{path}: entry in {section!r} needs 'date' and 'name'")
            day = item["date"]
            if not isinstance(day, date):  # PyYAML parses YYYY-MM-DD as datetime.date
                raise ValueError(f"{path}: entry {item['name']!r} 'date' must be YYYY-MM-DD")
            verified = item.get("verified", False)
            if not isinstance(verified, bool):
                raise ValueError(f"{path}: entry {item['name']!r} 'verified' must be a boolean")
            source = item.get("source")
            source_url = item.get("source_url")
            if verified and not (source and source_url):
                raise ValueError(
                    f"{path}: verified entry {item['name']!r} ({day}) "
                    "needs 'source' and 'source_url'"
                )
            entries.append(
                CalendarEntry(
                    day=day,
                    name=str(item["name"]),
                    category=category,
                    verified=verified,
                    source=source,
                    scope=item.get("scope"),
                    source_url=source_url,
                    note=item.get("note"),
                )
            )
    return entries
