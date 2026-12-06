"""Causal access to the Jerez parking SQLite database (spec § "Notación, datos y pérdida").

This module reconstructs per-section observations from the ``publications`` table following
"Cómo reconstruir una serie" in docs/infraestructura.md: the instant of each observation is
its ``Last-Modified`` header parsed to UTC (D-003), several downloads with the same
Last-Modified collapse to a single observation, and ``inferred`` rows (D-005) are exposed so
the method can exclude them or treat them as uncertainty.

Two invariants are enforced here rather than left to free DataFrame slicing:

* Causality (rule 2): every query takes an instant ``t`` and returns only observations whose
  ``last_modified <= t``. Data published after ``t`` can never influence a query at ``t``.
* Final-week embargo (rule 3, D-011): any read whose ``t`` falls in
  [2027-02-16 00:00, 2027-02-23 00:00) Europe/Madrid raises :class:`EmbargoError` unless the
  reader was built with ``final_eval=True``; every such attempt, granted or rejected, is
  appended to ``results/embargo_access.log`` before control returns.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import TracebackType
from zoneinfo import ZoneInfo

__all__ = ["CausalReader", "EmbargoError", "Observation", "default_embargo_log_path"]

_MADRID = ZoneInfo("Europe/Madrid")
# Final-week embargo window, half-open, in Europe/Madrid local time (spec rule 3).
_EMBARGO_START = datetime(2027, 2, 16, 0, 0, tzinfo=_MADRID)
_EMBARGO_END = datetime(2027, 2, 23, 0, 0, tzinfo=_MADRID)
_EMBARGO_WINDOW = "[2027-02-16 00:00, 2027-02-23 00:00) Europe/Madrid"


class EmbargoError(RuntimeError):
    """Raised when the embargoed final week is read without ``final_eval`` (spec rule 3)."""


@dataclass(frozen=True)
class Observation:
    """One reconstructed section observation (spec § "Notación, datos y pérdida").

    ``last_modified`` is the publication instant (UTC); ``fetched_utc`` is the capture time,
    whose gap to ``last_modified`` measures the update delay q3. ``total`` is the published
    capacity K at this instant (variable across time) and ``free`` the published free slots F.
    ``inferred`` marks rows reconstructed a posteriori for A->B->A repetitions (D-005).
    """

    section_guid: str
    last_modified: datetime
    fetched_utc: datetime
    snapshot_id: int
    total: int | None
    free: int | None
    state: int | None
    n_items: int | None
    n_items_free: int | None
    n_items_occ: int | None
    n_items_other: int | None
    inferred: bool


def default_embargo_log_path() -> Path:
    """Return the public audit log path ``<CAR-Park>/results/embargo_access.log`` (rule 3)."""
    # reader.py -> data -> carpark -> src -> CAR-Park
    return Path(__file__).resolve().parents[3] / "results" / "embargo_access.log"


def _as_utc(t: datetime, name: str = "t") -> datetime:
    """Require a timezone-aware instant and normalise it to UTC (internal time is UTC)."""
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware (internal time is UTC)")
    return t.astimezone(UTC)


def _parse_fetched(value: str) -> datetime:
    """Parse the ISO-8601 capture time stored for a publication, as UTC."""
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class CausalReader:
    """Read-only, causality- and embargo-aware access to the parking database.

    The database is opened read-only so raw data is never mutated (rule 9). Use as a context
    manager or call :meth:`close` when done.
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        final_eval: bool = False,
        embargo_log_path: str | Path | None = None,
    ) -> None:
        self._path = Path(db_path)
        self._final_eval = final_eval
        self._log_path = (
            Path(embargo_log_path) if embargo_log_path is not None else default_embargo_log_path()
        )
        # Read-only connection: the reader never writes to the raw database (rule 9).
        self._con = sqlite3.connect(f"file:{self._path}?mode=ro", uri=True)
        self._con.row_factory = sqlite3.Row

    # -- lifecycle ---------------------------------------------------------------------
    def __enter__(self) -> CausalReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying database connection."""
        self._con.close()

    # -- metadata (not time-indexed, so not embargo-gated) -----------------------------
    def section_guids(self) -> list[str]:
        """Return the sorted distinct section identifiers present in ``section_obs``."""
        rows = self._con.execute(
            "SELECT DISTINCT section_guid FROM section_obs ORDER BY section_guid"
        ).fetchall()
        return [str(r["section_guid"]) for r in rows]

    # -- observations ------------------------------------------------------------------
    def observations(
        self, section_guid: str, t: datetime, *, include_inferred: bool = True
    ) -> list[Observation]:
        """Return section observations with ``last_modified <= t``, oldest first (spec rule 2).

        ``t`` must be timezone-aware. Several downloads sharing a Last-Modified collapse to one
        observation (the earliest capture). With ``include_inferred=False`` the rows
        reconstructed for A->B->A repetitions (D-005) are dropped.
        """
        t_utc = _as_utc(t)
        self._check_embargo(t_utc, section_guid)

        # Join every correct download to its snapshot's section aggregate. We parse and filter
        # by Last-Modified in Python because RFC 1123 strings do not sort chronologically, and
        # causality must compare real instants, not text.
        rows = self._con.execute(
            """
            SELECT p.fetched_utc   AS fetched_utc,
                   p.last_modified AS last_modified,
                   p.snapshot_id   AS snapshot_id,
                   p.inferred      AS inferred,
                   o.total, o.free, o.state,
                   o.n_items, o.n_items_free, o.n_items_occ, o.n_items_other
            FROM publications p
            JOIN section_obs o
              ON o.snapshot_id = p.snapshot_id
            WHERE o.section_guid = ?
            """,
            (section_guid,),
        ).fetchall()

        parsed: list[tuple[datetime, datetime, sqlite3.Row]] = []
        for r in rows:
            lm = parsedate_to_datetime(r["last_modified"]).astimezone(UTC)
            if lm > t_utc:  # causality: nothing published after t
                continue
            if not include_inferred and int(r["inferred"]):
                continue
            parsed.append((lm, _parse_fetched(r["fetched_utc"]), r))

        # Deduplicate by Last-Modified: one observation per instant, keeping the earliest
        # capture. Sort by (last_modified, fetched_utc) for a deterministic choice.
        parsed.sort(key=lambda item: (item[0], item[1]))
        out: list[Observation] = []
        seen: set[datetime] = set()
        for lm, fetched, r in parsed:
            if lm in seen:
                continue
            seen.add(lm)
            out.append(
                Observation(
                    section_guid=section_guid,
                    last_modified=lm,
                    fetched_utc=fetched,
                    snapshot_id=int(r["snapshot_id"]),
                    total=r["total"],
                    free=r["free"],
                    state=r["state"],
                    n_items=r["n_items"],
                    n_items_free=r["n_items_free"],
                    n_items_occ=r["n_items_occ"],
                    n_items_other=r["n_items_other"],
                    inferred=bool(int(r["inferred"])),
                )
            )
        return out

    def latest(
        self, section_guid: str, t: datetime, *, include_inferred: bool = True
    ) -> Observation | None:
        """Return the most recent observation with ``last_modified <= t``, or ``None``."""
        obs = self.observations(section_guid, t, include_inferred=include_inferred)
        return obs[-1] if obs else None

    # -- embargo -----------------------------------------------------------------------
    def _check_embargo(self, t_utc: datetime, section_guid: str) -> None:
        """Log and enforce the final-week embargo for a query at ``t`` (rule 3, D-011)."""
        t_madrid = t_utc.astimezone(_MADRID)
        if not (_EMBARGO_START <= t_madrid < _EMBARGO_END):
            return  # not an embargo access: nothing to log or enforce
        granted = self._final_eval
        self._log_embargo_access(t_utc, section_guid, granted=granted)
        if not granted:
            raise EmbargoError(
                f"reading t={t_utc.isoformat()} falls in the embargoed final week "
                f"{_EMBARGO_WINDOW}; pass final_eval=True to read it"
            )

    def _log_embargo_access(self, t_utc: datetime, section_guid: str, *, granted: bool) -> None:
        """Append one JSON line recording an embargo access attempt (rule 3, D-011)."""
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "access_utc": datetime.now(UTC).isoformat(),
            "requested_t_utc": t_utc.isoformat(),
            "section_guid": section_guid,
            "final_eval": self._final_eval,
            "granted": granted,
            "window": _EMBARGO_WINDOW,
        }
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
