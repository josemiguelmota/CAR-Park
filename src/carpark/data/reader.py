"""Causal access to the Jerez parking SQLite database (spec § "Notación, datos y pérdida").

This module reconstructs per-section observations from the ``publications`` table following
"Cómo reconstruir una serie" in docs/infraestructura.md: the instant of each observation is
its ``Last-Modified`` header parsed to UTC (D-003), several CONSECUTIVE downloads of the same
file (same snapshot AND same ``Last-Modified``) collapse to a single observation while a
republication of the same content with a new ``Last-Modified`` (D-034) and a return to an earlier
snapshot (A->B->A) are new observations, and ``inferred`` rows (D-005) are exposed so the method
can exclude them or
treat them as uncertainty.

Two invariants are enforced here rather than left to free DataFrame slicing:

* Causality (rule 2, D-022): two distinct times gate every query at instant ``t``. A record's
  observation instant is its ``Last-Modified`` (D-003: it places the datum on the grid and feeds
  q3 = t - Last-Modified); its availability is its ``fetched_utc`` (when the system first had it).
  A record is admissible at ``t`` only if ``last_modified <= t`` AND ``fetched_utc <= t`` (for
  tables without their own ``fetched_utc`` -- snapshots, item_events, section_obs -- availability is
  the earliest ``fetched_utc`` of the publications that brought the snapshot). So a datum published
  before ``t`` but not yet downloaded at ``t`` is invisible, and data published after ``t`` can
  never influence a query at ``t``.
* Final-week embargo (rule 3, D-011, D-012). Strict gating: an access is an embargo access if
  the query instant ``t`` falls in the window (intent tripwire) **or** any observation that
  would be returned has a ``last_modified`` in the window
  [2027-02-16 00:00, 2027-02-23 00:00) Europe/Madrid. Every embargo access is logged before
  control returns, and raises :class:`EmbargoError` unless the reader was built for an
  explicit path:

    - ``final_eval=True``: the authorised final evaluation. Logged to ``embargo_access.log``.
    - ``live_mode=True``: the live service running on the capture server during the embargo week. It reads
      only already-published data (causal by nature, ``t = now``), can never read a future
      ``t``, cannot be activated from ``carpark.eval``, and logs to a **separate**
      ``live_access.log`` so the embargo audit log stays proof that no one evaluated early.

  With neither flag there is no ``t`` from which embargoed data can be obtained (D-012 B-1).
"""

from __future__ import annotations

import inspect
import json
import os
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import TracebackType
from zoneinfo import ZoneInfo

__all__ = [
    "CausalReader",
    "EmbargoError",
    "FetchLogRecord",
    "ItemEventRecord",
    "ItemRecord",
    "Observation",
    "PublicationRecord",
    "SectionMetadata",
    "SectionObsRecord",
    "SnapshotRecord",
    "default_embargo_log_path",
    "default_live_log_path",
]

_MADRID = ZoneInfo("Europe/Madrid")
# Final-week embargo window, half-open, in Europe/Madrid local time (spec rule 3, D-012).
_EMBARGO_START = datetime(2027, 2, 16, 0, 0, tzinfo=_MADRID)
_EMBARGO_END = datetime(2027, 2, 23, 0, 0, tzinfo=_MADRID)
_EMBARGO_WINDOW = "[2027-02-16 00:00, 2027-02-23 00:00) Europe/Madrid"


class EmbargoError(RuntimeError):
    """Raised when the embargoed final week is read without an explicit path (rule 3, D-012)."""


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


@dataclass(frozen=True)
class SectionMetadata:
    """Non-time-indexed metadata for a section (from the ``sections`` table)."""

    guid: str
    name: str | None
    type: str | None
    placement_type: str | None
    monitoring_type: str | None


@dataclass(frozen=True)
class PublicationRecord:
    """One correct download from ``publications`` (dataset-level; cadence, D-014)."""

    fetched_utc: datetime
    last_modified: datetime
    snapshot_id: int
    is_new: bool
    inferred: bool


@dataclass(frozen=True)
class SnapshotRecord:
    """One unique content snapshot from ``snapshots`` (content cadence, D-014)."""

    snapshot_id: int
    last_modified: datetime


@dataclass(frozen=True)
class FetchLogRecord:
    """One capture attempt from ``fetch_log`` (availability / q1; dataset audit, D-015)."""

    fetched_utc: datetime
    ok: bool
    changed: int | None
    message: str | None
    http_status: int | None
    latency_ms: float | None
    etag: str | None
    last_modified: str | None
    bytes: int | None
    listing_status: int | None
    listing_latency_ms: float | None


@dataclass(frozen=True)
class ItemRecord:
    """One sensor/slot from ``items`` (non-time-indexed metadata; dataset audit, D-015)."""

    guid: str
    section_guid: str
    name: str | None
    latitude: float | None
    longitude: float | None
    slot_type: str | None
    device_type: str | None
    first_seen_utc: str | None
    last_seen_utc: str | None


@dataclass(frozen=True)
class ItemEventRecord:
    """One sensor state change from ``item_events`` (dataset audit, D-015).

    ``last_modified`` is the originating snapshot's content time, used for causality/embargo.
    """

    snapshot_id: int
    item_guid: str
    status: int
    last_modified: datetime


@dataclass(frozen=True)
class SectionObsRecord:
    """One raw per-snapshot section aggregate from ``section_obs`` (dataset audit, D-015).

    ``last_modified`` is the originating snapshot's content time, used for causality/embargo.
    """

    snapshot_id: int
    section_guid: str
    total: int | None
    free: int | None
    state: int | None
    n_items: int | None
    n_items_free: int | None
    n_items_occ: int | None
    n_items_other: int | None
    last_modified: datetime


def default_embargo_log_path() -> Path:
    """Return the public audit log path ``<CAR-Park>/results/embargo_access.log`` (rule 3)."""
    # reader.py -> data -> carpark -> src -> CAR-Park
    return Path(__file__).resolve().parents[3] / "results" / "embargo_access.log"


def default_live_log_path() -> Path:
    """Return the live-access log path ``<CAR-Park>/results/live_access.log`` (D-012)."""
    return Path(__file__).resolve().parents[3] / "results" / "live_access.log"


def _resolve_log_path(
    explicit: str | Path | None, env_var: str, default_fn: Callable[[], Path]
) -> Path:
    """Pick a log path: explicit argument, else ``$env_var``, else the default (D-017)."""
    if explicit is not None:
        return Path(explicit)
    env_value = os.environ.get(env_var)
    if env_value:
        return Path(env_value)
    return default_fn()


def _as_utc(t: datetime, name: str = "t") -> datetime:
    """Require a timezone-aware instant and normalise it to UTC (internal time is UTC)."""
    if t.tzinfo is None or t.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware (internal time is UTC)")
    return t.astimezone(UTC)


def _in_embargo(dt_utc: datetime) -> bool:
    """Whether a UTC instant falls in the embargo window, compared in Europe/Madrid (D-012)."""
    local = dt_utc.astimezone(_MADRID)
    return _EMBARGO_START <= local < _EMBARGO_END


def _parse_fetched(value: str) -> datetime:
    """Parse the ISO-8601 capture time stored for a publication, as UTC."""
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _assert_not_called_from_eval() -> None:
    """Forbid activating live_mode from any carpark.eval module (D-012 decision 2, barrier)."""
    for frame_info in inspect.stack():
        name = frame_info.frame.f_globals.get("__name__", "")
        if name == "carpark.eval" or name.startswith("carpark.eval."):
            raise RuntimeError(
                "live_mode cannot be activated from carpark.eval (evaluation code must never "
                "read the embargoed week through the live path)"
            )


class CausalReader:
    """Read-only, causality- and embargo-aware access to the parking database.

    The database is opened read-only so raw data is never mutated (rule 9). ``final_eval`` and
    ``live_mode`` are mutually exclusive explicit paths through the embargo (D-012). Use as a
    context manager or call :meth:`close` when done.
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        final_eval: bool = False,
        live_mode: bool = False,
        embargo_log_path: str | Path | None = None,
        live_log_path: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if final_eval and live_mode:
            raise ValueError("final_eval and live_mode are mutually exclusive paths")
        if live_mode:
            _assert_not_called_from_eval()
        self._path = Path(db_path)
        self._final_eval = final_eval
        self._live_mode = live_mode
        # Log path preference (D-017): explicit argument > environment variable > default. The
        # environment override lets tests and audits write to a temporary file so the real audit
        # logs only ever record genuine data accesses.
        self._embargo_log_path = _resolve_log_path(
            embargo_log_path, "CARPARK_EMBARGO_LOG", default_embargo_log_path
        )
        self._live_log_path = _resolve_log_path(
            live_log_path, "CARPARK_LIVE_LOG", default_live_log_path
        )
        # Injected so results never depend on the system clock (determinism); defaults to wall
        # clock, which live_mode uses to refuse a future t.
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(UTC))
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

        ``t`` must be timezone-aware. Causality (rule 2, D-022) uses both times: a row is admissible
        only if its observation instant ``last_modified <= t`` AND its availability ``fetched_utc <=
        t`` (the system cannot use a download it had not yet made). The result follows the
        publications timeline ordered by ``fetched_utc`` ("what was published at t" is fixed by the
        last publication seen by then, D-022), so the last element is the value published at ``t``.
        Consecutive downloads of the same file (same ``snapshot_id`` and same ``last_modified``)
        collapse to one observation; a republication of the same content with a new
        ``last_modified`` is a new observation (D-034), and so is an A->B->A revert. With
        ``include_inferred=False`` the rows reconstructed for A->B->A repetitions (D-005) are
        dropped (but still count for the embargo gate). The embargo (rule 3, D-012) is enforced on
        ``last_modified`` before any data returns.
        """
        t_utc = _as_utc(t)
        self._check_live_future(t_utc)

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

        # Causality (D-022): drop anything published after t (last_modified) or not yet downloaded
        # at t (fetched_utc), before anything else is built or returned.
        causal: list[tuple[datetime, datetime, sqlite3.Row]] = []
        for r in rows:
            lm = parsedate_to_datetime(r["last_modified"]).astimezone(UTC)
            fetched = _parse_fetched(r["fetched_utc"])
            if lm > t_utc or fetched > t_utc:
                continue
            causal.append((lm, fetched, r))

        # Embargo gate (strict): on t (tripwire) and on the last_modified of causal rows. We
        # gate on the full causal set, before include_inferred, so dropping inferred rows can
        # never be used to slip past the embargo.
        self._enforce_embargo(t_utc, section_guid, [lm for lm, _, _ in causal])

        # Order by availability (fetched_utc): "what was published at t" is fixed by the last
        # publication seen by then (D-022), so the series follows the publications timeline, not the
        # Last-Modified order (which need not be monotonic across an A->B->A revert). Last-Modified
        # breaks fetched ties deterministically.
        causal.sort(key=lambda item: (item[1], item[0]))
        # Collapse consecutive downloads of the same FILE -- same snapshot_id AND same Last-Modified
        # (the 60 s poll re-reading it) -- into a single observation (D-034). A republication of the
        # same content with a new Last-Modified is a new observation (D-003: Last-Modified is the
        # observation instant): it fills its own grid step, feeds q2 and not q1, and q3 uses its own
        # Last-Modified. A return to an earlier snapshot (A->B->A) is also a new observation.
        out: list[Observation] = []
        prev_key: tuple[int, datetime] | None = None
        for lm, fetched, r in causal:
            if not include_inferred and int(r["inferred"]):
                continue
            snapshot_id = int(r["snapshot_id"])
            key = (snapshot_id, lm)
            if key == prev_key:
                continue
            prev_key = key
            out.append(
                Observation(
                    section_guid=section_guid,
                    last_modified=lm,
                    fetched_utc=fetched,
                    snapshot_id=snapshot_id,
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
        """Return the value published at ``t``, or ``None`` (D-022).

        This is the observation from the last publication with ``fetched_utc <= t`` (and
        ``last_modified <= t``), i.e. the state served at ``t`` -- after an A->B->A revert it is A,
        not the snapshot with the greatest Last-Modified.
        """
        obs = self.observations(section_guid, t, include_inferred=include_inferred)
        return obs[-1] if obs else None

    def _check_live_future(self, t_utc: datetime) -> None:
        """In live_mode, forbid reading a future t (D-012 decision 2, condition 1)."""
        if self._live_mode:
            now = _as_utc(self._clock(), "clock")
            if t_utc > now:
                raise ValueError("live_mode cannot read a future t (t must be <= now)")

    def _table_exists(self, name: str) -> bool:
        row = self._con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        return row is not None

    def _snapshot_availability(self) -> dict[int, datetime]:
        """Return each snapshot's availability time (D-022): the earliest ``fetched_utc`` of the
        publications that brought it. A snapshot is available at ``t`` only once the system had
        first seen it; for an A->B->A repetition that is the minimum fetched time, so the snapshot
        is never revealed before it was first downloaded.
        """
        if not self._table_exists("publications"):
            return {}
        rows = self._con.execute(
            "SELECT snapshot_id, fetched_utc FROM publications"
        ).fetchall()
        avail: dict[int, datetime] = {}
        for r in rows:
            sid = int(r["snapshot_id"])
            fetched = _parse_fetched(r["fetched_utc"])
            if sid not in avail or fetched < avail[sid]:
                avail[sid] = fetched
        return avail

    # -- dataset-level reads (single access point, D-015) -------------------------------
    def _first_appearance(self, t_utc: datetime) -> dict[str, datetime]:
        """Return each section's earliest available first ``last_modified`` at ``t`` (D-021, D-022).

        A section counts only through a publication that is causally admissible at ``t`` (both its
        ``last_modified <= t`` and its availability ``fetched_utc <= t``, read straight from the
        publication, which is the real time series); the earliest such ``last_modified`` per section
        is the first appearance the system could know at ``t``.
        """
        if not (self._table_exists("section_obs") and self._table_exists("publications")):
            return {}
        rows = self._con.execute(
            "SELECT o.section_guid AS section_guid, p.last_modified AS last_modified, "
            "p.fetched_utc AS fetched_utc "
            "FROM section_obs o JOIN publications p ON p.snapshot_id = o.snapshot_id"
        ).fetchall()
        first: dict[str, datetime] = {}
        for r in rows:
            lm = parsedate_to_datetime(r["last_modified"]).astimezone(UTC)
            fetched = _parse_fetched(r["fetched_utc"])
            if lm > t_utc or fetched > t_utc:
                continue
            guid = str(r["section_guid"])
            if guid not in first or lm < first[guid]:
                first[guid] = lm
        return first

    def section_metadata(self, t: datetime) -> dict[str, SectionMetadata]:
        """Return metadata for sections first seen with ``last_modified <= t`` (causal, gated).

        Causality (rule 2, D-021): only sections whose first appearance in ``section_obs`` is at or
        before ``t`` are returned, so the section catalogue cannot reveal a section that only shows
        up later. The embargo (rule 3, D-012) is enforced on those first-appearance instants: if a
        returnable section first appeared in the embargoed week, the access is logged and refused
        unless ``final_eval``/``live_mode``. Empty if the ``sections`` table is absent.
        """
        t_utc = _as_utc(t)
        self._check_live_future(t_utc)
        if not self._table_exists("sections"):
            return {}
        visible = self._first_appearance(t_utc)
        self._enforce_embargo(t_utc, "<section_metadata>", list(visible.values()))
        rows = self._con.execute(
            "SELECT guid, name, type, placement_type, monitoring_type FROM sections"
        ).fetchall()
        return {
            str(r["guid"]): SectionMetadata(
                guid=str(r["guid"]),
                name=r["name"],
                type=r["type"],
                placement_type=r["placement_type"],
                monitoring_type=r["monitoring_type"],
            )
            for r in rows
            if str(r["guid"]) in visible
        }

    def publication_records(self, t: datetime) -> list[PublicationRecord]:
        """Return every correct download with ``last_modified <= t`` (causal, embargo-gated).

        Dataset-level access for cadence/coverage analysis (D-014). Causality uses both times
        (D-022): ``last_modified <= t`` AND ``fetched_utc <= t``. Includes inferred rows and is not
        deduplicated by Last-Modified; records are ordered by ``(last_modified, fetched_utc)``.
        """
        t_utc = _as_utc(t)
        self._check_live_future(t_utc)
        rows = self._con.execute(
            "SELECT fetched_utc, last_modified, snapshot_id, is_new, inferred FROM publications"
        ).fetchall()
        parsed: list[tuple[datetime, datetime, sqlite3.Row]] = []
        for r in rows:
            lm = parsedate_to_datetime(r["last_modified"]).astimezone(UTC)
            fetched = _parse_fetched(r["fetched_utc"])
            if lm > t_utc or fetched > t_utc:
                continue
            parsed.append((lm, fetched, r))
        self._enforce_embargo(t_utc, "<publications>", [lm for lm, _, _ in parsed])
        parsed.sort(key=lambda item: (item[0], item[1]))
        return [
            PublicationRecord(
                fetched_utc=fetched,
                last_modified=lm,
                snapshot_id=int(r["snapshot_id"]),
                is_new=bool(int(r["is_new"])),
                inferred=bool(int(r["inferred"])),
            )
            for lm, fetched, r in parsed
        ]

    def snapshot_records(self, t: datetime) -> list[SnapshotRecord]:
        """Return unique content snapshots with ``last_modified <= t`` (causal, embargo-gated).

        Dataset-level access for content cadence (D-014). Ordered by ``last_modified``. Causality
        uses both times (D-022): ``last_modified <= t`` AND the snapshot's availability (the
        earliest ``fetched_utc`` of the publications that brought it) ``<= t``.
        """
        t_utc = _as_utc(t)
        self._check_live_future(t_utc)
        if not self._table_exists("snapshots"):
            return []
        avail = self._snapshot_availability()
        rows = self._con.execute("SELECT id, last_modified FROM snapshots").fetchall()
        parsed: list[tuple[datetime, sqlite3.Row]] = []
        for r in rows:
            lm = parsedate_to_datetime(r["last_modified"]).astimezone(UTC)
            fetched = avail.get(int(r["id"]))
            if lm > t_utc or fetched is None or fetched > t_utc:
                continue
            parsed.append((lm, r))
        self._enforce_embargo(t_utc, "<snapshots>", [lm for lm, _ in parsed])
        parsed.sort(key=lambda item: item[0])
        return [SnapshotRecord(snapshot_id=int(r["id"]), last_modified=lm) for lm, r in parsed]

    def fetch_log(self, t: datetime) -> list[FetchLogRecord]:
        """Return capture attempts with ``fetched_utc <= t`` (causal, embargo-gated).

        Dataset-level access for availability/coverage analysis (q1, D-015), including failed
        attempts. For ``fetch_log`` the only causal time is its availability ``fetched_utc``
        (D-022): a capture attempt's own ``last_modified`` header is heterogeneous and may be
        absent, so it does not gate; what matters is whether the system had made the attempt by
        ``t``. Ordered
        by ``fetched_utc``. The embargo is likewise gated on ``fetched_utc`` (an attempt during the
        embargo week reveals that week's availability).
        """
        t_utc = _as_utc(t)
        self._check_live_future(t_utc)
        if not self._table_exists("fetch_log"):
            return []
        rows = self._con.execute("SELECT * FROM fetch_log").fetchall()
        parsed: list[tuple[datetime, sqlite3.Row]] = []
        for r in rows:
            fetched = _parse_fetched(r["fetched_utc"])
            if fetched > t_utc:
                continue
            parsed.append((fetched, r))
        self._enforce_embargo(t_utc, "<fetch_log>", [f for f, _ in parsed])
        parsed.sort(key=lambda item: item[0])
        return [
            FetchLogRecord(
                fetched_utc=fetched,
                ok=bool(int(r["ok"])),
                changed=r["changed"],
                message=r["message"],
                http_status=r["http_status"],
                latency_ms=r["latency_ms"],
                etag=r["etag"],
                last_modified=r["last_modified"],
                bytes=r["bytes"],
                listing_status=r["listing_status"],
                listing_latency_ms=r["listing_latency_ms"],
            )
            for fetched, r in parsed
        ]

    def items(self) -> list[ItemRecord]:
        """Return every sensor/slot (non-time-indexed metadata; empty if table absent)."""
        if not self._table_exists("items"):
            return []
        rows = self._con.execute(
            "SELECT guid, section_guid, name, latitude, longitude, slot_type, device_type, "
            "first_seen_utc, last_seen_utc FROM items ORDER BY section_guid, guid"
        ).fetchall()
        return [
            ItemRecord(
                guid=str(r["guid"]),
                section_guid=str(r["section_guid"]),
                name=r["name"],
                latitude=r["latitude"],
                longitude=r["longitude"],
                slot_type=r["slot_type"],
                device_type=r["device_type"],
                first_seen_utc=r["first_seen_utc"],
                last_seen_utc=r["last_seen_utc"],
            )
            for r in rows
        ]

    def item_events(self, t: datetime) -> list[ItemEventRecord]:
        """Return sensor state changes from snapshots with ``last_modified <= t`` (gated).

        Dataset-level access for sensor reconstruction (D-015). Ordered by ``(snapshot_id,
        item_guid)``. Causality (D-022) uses both the originating snapshot's content time
        (``last_modified <= t``) and its availability (earliest ``fetched_utc`` of the publications
        that brought it ``<= t``); the embargo uses the content time.
        """
        t_utc = _as_utc(t)
        self._check_live_future(t_utc)
        if not (self._table_exists("item_events") and self._table_exists("snapshots")):
            return []
        avail = self._snapshot_availability()
        rows = self._con.execute(
            """
            SELECT e.snapshot_id AS snapshot_id, e.item_guid AS item_guid, e.status AS status,
                   s.last_modified AS last_modified
            FROM item_events e
            JOIN snapshots s ON s.id = e.snapshot_id
            """
        ).fetchall()
        parsed: list[tuple[datetime, sqlite3.Row]] = []
        for r in rows:
            lm = parsedate_to_datetime(r["last_modified"]).astimezone(UTC)
            fetched = avail.get(int(r["snapshot_id"]))
            if lm > t_utc or fetched is None or fetched > t_utc:
                continue
            parsed.append((lm, r))
        self._enforce_embargo(t_utc, "<item_events>", [lm for lm, _ in parsed])
        parsed.sort(key=lambda item: (int(item[1]["snapshot_id"]), str(item[1]["item_guid"])))
        return [
            ItemEventRecord(
                snapshot_id=int(r["snapshot_id"]),
                item_guid=str(r["item_guid"]),
                status=int(r["status"]),
                last_modified=lm,
            )
            for lm, r in parsed
        ]

    def section_obs(
        self, t: datetime, *, section_guid: str | None = None
    ) -> list[SectionObsRecord]:
        """Return raw per-snapshot section aggregates with ``last_modified <= t`` (gated).

        Dataset-level access for integrity checks on the aggregates (D-015). Optionally filtered
        to one section. Ordered by ``(last_modified, snapshot_id, section_guid)``. Causality (D-022)
        uses both the snapshot's content time (``last_modified <= t``) and its availability (the
        earliest ``fetched_utc`` of the publications that brought it, ``<= t``); the embargo uses
        the content time.
        """
        t_utc = _as_utc(t)
        self._check_live_future(t_utc)
        if not (self._table_exists("section_obs") and self._table_exists("snapshots")):
            return []
        avail = self._snapshot_availability()
        query = (
            "SELECT o.snapshot_id AS snapshot_id, o.section_guid AS section_guid, o.total, "
            "o.free, o.state, o.n_items, o.n_items_free, o.n_items_occ, o.n_items_other, "
            "s.last_modified AS last_modified "
            "FROM section_obs o JOIN snapshots s ON s.id = o.snapshot_id"
        )
        params: tuple[str, ...] = ()
        if section_guid is not None:
            query += " WHERE o.section_guid = ?"
            params = (section_guid,)
        rows = self._con.execute(query, params).fetchall()
        parsed: list[tuple[datetime, sqlite3.Row]] = []
        for r in rows:
            lm = parsedate_to_datetime(r["last_modified"]).astimezone(UTC)
            fetched = avail.get(int(r["snapshot_id"]))
            if lm > t_utc or fetched is None or fetched > t_utc:
                continue
            parsed.append((lm, r))
        self._enforce_embargo(t_utc, "<section_obs>", [lm for lm, _ in parsed])
        parsed.sort(
            key=lambda item: (item[0], int(item[1]["snapshot_id"]), str(item[1]["section_guid"]))
        )
        return [
            SectionObsRecord(
                snapshot_id=int(r["snapshot_id"]),
                section_guid=str(r["section_guid"]),
                total=r["total"],
                free=r["free"],
                state=r["state"],
                n_items=r["n_items"],
                n_items_free=r["n_items_free"],
                n_items_occ=r["n_items_occ"],
                n_items_other=r["n_items_other"],
                last_modified=lm,
            )
            for lm, r in parsed
        ]

    def integrity_check(self) -> str:
        """Run SQLite ``PRAGMA integrity_check`` and return its result (health check; D-015)."""
        row = self._con.execute("PRAGMA integrity_check").fetchone()
        return str(row[0]) if row is not None else "unknown"

    # -- embargo -----------------------------------------------------------------------
    def _enforce_embargo(
        self,
        t_utc: datetime,
        label: str,
        last_modifieds: list[datetime],
    ) -> None:
        """Log and enforce the final-week embargo for a query (rule 3, D-011, D-012 B-1).

        ``last_modifieds`` are the (causally admissible) instants that would be returned;
        ``label`` names the access in the audit log (a section guid, or ``<publications>`` /
        ``<snapshots>`` for dataset-level reads).
        """
        t_in_window = _in_embargo(t_utc)
        n_in_window = sum(1 for lm in last_modifieds if _in_embargo(lm))
        if not t_in_window and not n_in_window:
            return  # not an embargo access: nothing to log or enforce

        reasons: list[str] = []
        if t_in_window:
            reasons.append("t_tripwire")
        if n_in_window:
            reasons.append("last_modified_in_window")

        if self._live_mode:
            # Live path: allowed and recorded on the separate live channel (D-012 decision 2).
            self._write_log(
                self._live_log_path, t_utc, label, reasons, n_in_window,
                granted=True, mode="live",
            )
            return
        if self._final_eval:
            self._write_log(
                self._embargo_log_path, t_utc, label, reasons, n_in_window,
                granted=True, mode="final_eval",
            )
            return
        # No explicit path: record the attempt as denied, then refuse.
        self._write_log(
            self._embargo_log_path, t_utc, label, reasons, n_in_window,
            granted=False, mode="denied",
        )
        raise EmbargoError(
            f"reading {label} would touch the embargoed final week "
            f"{_EMBARGO_WINDOW} (reasons: {', '.join(reasons)}); pass final_eval=True for the "
            f"final evaluation, or use live_mode during the week"
        )

    def _write_log(
        self,
        path: Path,
        t_utc: datetime,
        label: str,
        reasons: list[str],
        n_in_window: int,
        *,
        granted: bool,
        mode: str,
    ) -> None:
        """Append one JSON line recording an embargo/live access attempt (rule 3, D-011)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "access_utc": datetime.now(UTC).isoformat(),
            "requested_t_utc": t_utc.isoformat(),
            "section_guid": label,
            "mode": mode,
            "final_eval": self._final_eval,
            "live_mode": self._live_mode,
            "granted": granted,
            "reasons": reasons,
            "n_observations_in_window": n_in_window,
            "window": _EMBARGO_WINDOW,
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
