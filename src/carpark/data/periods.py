"""Load the study's temporal boundaries from ``experiments/periods.yaml`` (D-016).

The dates live in one versioned file so the Makefile, the code and the protocol agree. Upper
bounds are exclusive (half-open), matching the embargo semantics. UTC is authoritative; the
Madrid value is cross-checked on load to catch a wrong conversion.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

__all__ = ["Periods", "default_periods_path", "load_periods", "resolve_until"]

_MADRID = ZoneInfo("Europe/Madrid")
# Order the boundaries must follow (strictly increasing).
_ORDER = (
    "development_end",
    "protocol_b_start",
    "live_start",
    "embargo_start",
    "embargo_end",
)


@dataclass(frozen=True)
class Periods:
    """The study's temporal boundaries as UTC tz-aware instants (D-016)."""

    development_end: datetime
    protocol_b_start: datetime
    live_start: datetime
    embargo_start: datetime
    embargo_end: datetime

    def get(self, name: str) -> datetime:
        """Return a boundary by name (e.g. ``development_end``)."""
        valid = {f.name for f in fields(self)}
        if name not in valid:
            raise KeyError(f"unknown period {name!r}; known: {sorted(valid)}")
        return getattr(self, name)  # type: ignore[no-any-return]


def default_periods_path() -> Path:
    """Return ``<CAR-Park>/experiments/periods.yaml``."""
    # periods.py -> data -> carpark -> src -> CAR-Park
    return Path(__file__).resolve().parents[3] / "experiments" / "periods.yaml"


def _parse_utc(text: str, name: str) -> datetime:
    value = text.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"period {name!r}: UTC value must be timezone-aware")
    return dt.astimezone(UTC)


def load_periods(path: str | Path | None = None) -> Periods:
    """Load and validate the study periods (D-016). Raises ``ValueError`` on a bad file."""
    path = Path(path) if path is not None else default_periods_path()
    if not path.exists():
        raise FileNotFoundError(f"periods file not found: {path}")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or "periods" not in doc:
        raise ValueError(f"{path}: missing top-level 'periods' mapping")
    raw = doc["periods"]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: 'periods' must be a mapping")

    resolved: dict[str, datetime] = {}
    for name in _ORDER:
        if name not in raw:
            raise ValueError(f"{path}: missing period {name!r}")
        entry = raw[name]
        if not isinstance(entry, dict) or "utc" not in entry or "madrid" not in entry:
            raise ValueError(f"{path}: period {name!r} must have 'madrid' and 'utc'")
        utc_dt = _parse_utc(str(entry["utc"]), name)
        # Cross-check the Madrid value converts to the same instant (catches a wrong offset).
        madrid_naive = datetime.fromisoformat(str(entry["madrid"]))
        if madrid_naive.tzinfo is not None:
            raise ValueError(f"{path}: period {name!r} 'madrid' must be a naive local time")
        madrid_dt = madrid_naive.replace(tzinfo=_MADRID).astimezone(UTC)
        if madrid_dt != utc_dt:
            raise ValueError(
                f"{path}: period {name!r} Madrid/UTC mismatch "
                f"({entry['madrid']} Madrid != {entry['utc']})"
            )
        resolved[name] = utc_dt

    # Exclusive, strictly increasing boundaries.
    for earlier, later in pairwise(_ORDER):
        if not resolved[earlier] < resolved[later]:
            raise ValueError(
                f"{path}: boundaries must strictly increase, but {earlier} >= {later}"
            )
    return Periods(**resolved)


def resolve_until(
    until: str | None, *, field: str = "development_end", path: str | Path | None = None
) -> tuple[datetime, str]:
    """Resolve the cutoff ``t`` for a build: the ``--until`` string if given, else a period.

    Returns the UTC instant and a short source description for the manifest. There is no
    "now" default (D-016): if ``until`` is omitted the named period is read from periods.yaml,
    which fails loudly when the file or field is missing.
    """
    if until is not None:
        return _parse_utc(until, "until"), "cli"
    return load_periods(path).get(field), f"periods.yaml:{field}"


def main(argv: list[str] | None = None) -> None:
    """CLI: print one boundary as a UTC ISO string (used by the Makefile)."""
    parser = argparse.ArgumentParser(description="Print a study boundary from periods.yaml.")
    parser.add_argument("--field", default="development_end", help="Boundary name to print.")
    parser.add_argument("--path", type=Path, default=None, help="Override periods.yaml path.")
    args = parser.parse_args(argv)
    periods = load_periods(args.path)
    print(periods.get(args.field).isoformat())


if __name__ == "__main__":
    main()
