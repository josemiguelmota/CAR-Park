"""Load the study's temporal boundaries from ``experiments/periods.yaml`` (D-016).

The dates live in one versioned file so the Makefile, the code and the protocol agree. Upper
bounds are exclusive (half-open), matching the embargo semantics. UTC is authoritative; the
Madrid value is cross-checked on load to catch a wrong conversion.

The same file carries the prediction emission offset (D-030): the single accessor
:func:`emission_offset` (and :func:`emission_instant` / :func:`emission_schedule` built on it) is
the only source of the emission instant for the replay and the live service.

It also holds the set of admitted forecast horizons (D-031) and the validator every experiment /
live configuration and every CLI that takes a horizon must call.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from carpark.data.grid import GRID_STEP, floor_to_step

__all__ = [
    "ALLOWED_HORIZONS_MIN",
    "EMISSION_OFFSET_KEY",
    "Periods",
    "default_periods_path",
    "emission_instant",
    "emission_offset",
    "emission_schedule",
    "load_periods",
    "resolve_until",
    "validate_horizon_config",
]

# periods.yaml key of the prediction emission offset in seconds (D-030; registered, D-052).
EMISSION_OFFSET_KEY = "prediction_emission_offset_s"

# Admitted forecast horizons in minutes: spec §"Notación" fixes h in {3, 6, 12, 24} steps of 5 min.
# D-031: experiment and live configurations accept only these; h = 0 is for tests only (the replay
# engine itself still accepts it, see carpark.eval.replay).
ALLOWED_HORIZONS_MIN: tuple[int, ...] = (15, 30, 60, 120)

_MADRID = ZoneInfo("Europe/Madrid")
# Order the boundaries must follow (strictly increasing).
_ORDER = (
    "development_end",
    "protocol_b_start",
    "live_start",
    "embargo_start",
    "embargo_end",
)
# Boundaries that may coincide with protocol_b_start, so they are outside the strict chain; each
# lies strictly between development_end and live_start, and evidence_start >= v_origins_end
# (the H2/H3 evidence never overlaps the origins that estimate v, D-038 1, D-053).
_EXTRA = ("v_origins_end", "evidence_start")


@dataclass(frozen=True)
class Periods:
    """The study's temporal boundaries as UTC tz-aware instants (D-016)."""

    development_end: datetime
    protocol_b_start: datetime
    live_start: datetime
    embargo_start: datetime
    embargo_end: datetime
    v_origins_end: datetime
    evidence_start: datetime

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
    for name in (*_ORDER, *_EXTRA):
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
    for name in _EXTRA:
        if not resolved["development_end"] < resolved[name] < resolved["live_start"]:
            raise ValueError(
                f"{path}: {name} must lie strictly between development_end and live_start"
            )
    if resolved["evidence_start"] < resolved["v_origins_end"]:
        raise ValueError(
            f"{path}: evidence_start must not precede v_origins_end (D-038 1: the H2/H3 evidence "
            "never overlaps the origins of v)"
        )
    return Periods(**resolved)


def emission_offset(path: str | Path | None = None) -> timedelta:
    """Return the prediction emission offset after each step start (D-030; spec §2 grid).

    Read from ``prediction_emission_offset_s`` in periods.yaml: an integer number of seconds with
    ``0 < offset < GRID_STEP``. Raises ``ValueError`` if it is missing or invalid. This is the ONLY
    reader of the value; replay and live must go through it (guarded by a test).
    """
    path = Path(path) if path is not None else default_periods_path()
    if not path.exists():
        raise FileNotFoundError(f"periods file not found: {path}")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or EMISSION_OFFSET_KEY not in doc:
        raise ValueError(f"{path}: missing top-level {EMISSION_OFFSET_KEY!r} (D-030)")
    raw = doc[EMISSION_OFFSET_KEY]
    step_s = int(GRID_STEP.total_seconds())
    if isinstance(raw, bool) or not isinstance(raw, int) or not 0 < raw < step_s:
        raise ValueError(
            f"{path}: {EMISSION_OFFSET_KEY} must be an integer in (0, {step_s}) seconds, "
            f"got {raw!r}"
        )
    return timedelta(seconds=raw)


def emission_instant(step_utc: datetime, *, path: str | Path | None = None) -> datetime:
    """Return the emission instant of the prediction made at grid step ``step_utc`` (D-030).

    ``step_utc`` must be a timezone-aware 5-minute grid step start; the result is
    ``step_utc + emission_offset()`` in UTC.
    """
    if step_utc.tzinfo is None or step_utc.utcoffset() is None:
        raise ValueError("step_utc must be timezone-aware (internal time is UTC)")
    step_utc = step_utc.astimezone(UTC)
    if floor_to_step(step_utc) != step_utc:
        raise ValueError(f"step_utc {step_utc.isoformat()} is not a grid step start")
    return step_utc + emission_offset(path)


def emission_schedule(
    t_start: datetime, t_end: datetime, *, path: str | Path | None = None
) -> list[tuple[datetime, datetime]]:
    """Return ``(step_utc, emission_utc)`` for every emission instant in ``[t_start, t_end]``.

    One prediction per grid step ``s``, emitted at ``s + emission_offset()`` (D-030), in
    chronological order. Both bounds are inclusive and must be timezone-aware.
    """
    for name, dt in (("t_start", t_start), ("t_end", t_end)):
        if dt.tzinfo is None or dt.utcoffset() is None:
            raise ValueError(f"{name} must be timezone-aware (internal time is UTC)")
    offset = emission_offset(path)
    first = floor_to_step(t_start - offset)
    if first + offset < t_start:
        first += GRID_STEP
    last = floor_to_step(t_end - offset)
    out: list[tuple[datetime, datetime]] = []
    cur = first
    while cur <= last:
        out.append((cur, cur + offset))
        cur += GRID_STEP
    return out


def validate_horizon_config(horizon_min: object, *, source: str = "horizon_min") -> int:
    """Return ``horizon_min`` if it is an admitted horizon, else raise ``ValueError`` (D-031).

    Admitted: an integer number of minutes in :data:`ALLOWED_HORIZONS_MIN` (spec §"Notación").
    ``bool`` and floats are rejected even when numerically equal. ``source`` names the config key
    or CLI option in the error message. Configuration-layer check only: ``run_replay`` keeps
    accepting h = 0 for the alignment tests.
    """
    allowed = "{" + ", ".join(str(h) for h in ALLOWED_HORIZONS_MIN) + "}"
    if isinstance(horizon_min, bool) or not isinstance(horizon_min, int):
        raise ValueError(
            f"{source}: horizon must be an integer number of minutes in {allowed}, "
            f"got {horizon_min!r}"
        )
    if horizon_min not in ALLOWED_HORIZONS_MIN:
        raise ValueError(
            f"{source}: horizon {horizon_min} min is not admitted; experiments and live accept "
            f"only {allowed} minutes (D-031; h=0 is for tests only)"
        )
    return horizon_min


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
