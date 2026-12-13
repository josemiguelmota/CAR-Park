"""The data cut shared by the protocol, ``make series`` and the cadence (D-032 1, 8 and 11).

* The cut is the ``fetched_utc`` of the last ``fetch_log`` attempt (successful or not) available
  at the requested instant (D-022 availability), never after a ceiling (``development_end`` for the
  protocol, D-033). Steps after it are never materialised: the data does not exist yet.
* Only grid steps ``s`` with ``s + emission_offset() <= cut`` are materialised (D-032 8, D-030):
  the datum of a step is expected ``offset`` after its start, so a cut in the first minute of a
  step does not leave an artificial empty step at the end of every series.
* :func:`check_collector_silence` refuses a cut whose last capture attempt is more than 10 min
  before the requested instant (D-032 11): a collector outage at the end of the period is not
  hidden by an earlier cut.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from carpark.data.grid import floor_to_step
from carpark.data.periods import emission_offset
from carpark.data.reader import CausalReader

__all__ = [
    "MAX_COLLECTOR_SILENCE",
    "DataCut",
    "check_collector_silence",
    "last_step_for_cut",
    "resolve_data_cut",
]

# D-032 11: longest accepted gap between the last capture attempt and the requested cut.
MAX_COLLECTOR_SILENCE = timedelta(minutes=10)


def last_step_for_cut(cut: datetime, *, offset: timedelta | None = None) -> datetime:
    """Last grid step ``s`` with ``s + offset <= cut`` (D-032 8); ``offset`` defaults to D-030."""
    off = emission_offset() if offset is None else offset
    return floor_to_step(cut - off)


@dataclass(frozen=True)
class DataCut:
    """The cutoff: the last datum available, never past the ceiling (D-032 H-1, 8).

    ``until_utc`` is the ``fetched_utc`` of the last ``fetch_log`` attempt (successful or not)
    available at ``requested_utc`` (D-022 availability). ``last_step_utc`` is the last grid step
    whose emission instant ``s + offset`` is not after ``until_utc`` (D-030); no later step is
    materialised.
    """

    until_utc: datetime
    until_source: str
    requested_utc: datetime
    requested_source: str
    ceiling_utc: datetime
    last_fetch_utc: datetime
    last_ok_fetch_utc: datetime | None
    last_step_utc: datetime
    emission_offset_s: int

    @property
    def until(self) -> datetime:
        """Alias of ``until_utc``."""
        return self.until_utc

    def as_manifest(self) -> dict[str, str | int | None]:
        """JSON-ready record of the cut for the manifest and ``_index.json``."""
        return {
            "until_utc": self.until_utc.isoformat(),
            "until_source": self.until_source,
            "requested_until_utc": self.requested_utc.isoformat(),
            "requested_until_source": self.requested_source,
            "ceiling_utc": self.ceiling_utc.isoformat(),
            "last_fetch_utc": self.last_fetch_utc.isoformat(),
            "last_ok_fetch_utc": (
                self.last_ok_fetch_utc.isoformat() if self.last_ok_fetch_utc else None
            ),
            "last_step_utc": self.last_step_utc.isoformat(),
            "emission_offset_s": self.emission_offset_s,
        }


def resolve_data_cut(
    reader: CausalReader,
    requested: datetime,
    requested_source: str,
    *,
    ceiling: datetime,
    offset: timedelta | None = None,
) -> DataCut:
    """Cut at the last ``fetch_log`` attempt available at ``requested`` (D-032 H-1, 8; D-033).

    Raises ``ValueError`` if ``requested`` is after ``ceiling`` or if no capture attempt is
    available at ``requested``. ``offset`` defaults to the D-030 accessor (never a literal).
    """
    if requested > ceiling:
        raise ValueError(
            f"protocol cutoff {requested.isoformat()} is after development_end "
            f"{ceiling.isoformat()} (D-033): the protocol uses development data only"
        )
    attempts = reader.fetch_log(requested)
    if not attempts:
        raise ValueError(f"no fetch_log attempt available at {requested.isoformat()}")
    last = attempts[-1].fetched_utc
    ok = [a.fetched_utc for a in attempts if a.ok]
    until = min(requested, last)
    source = (
        f"fetch_log:last_fetched_utc<={requested_source}" if until < requested
        else requested_source
    )
    off = emission_offset() if offset is None else offset
    return DataCut(
        until_utc=until,
        until_source=source,
        requested_utc=requested,
        requested_source=requested_source,
        ceiling_utc=ceiling,
        last_fetch_utc=last,
        last_ok_fetch_utc=ok[-1] if ok else None,
        last_step_utc=last_step_for_cut(until, offset=off),
        emission_offset_s=int(off.total_seconds()),
    )


def check_collector_silence(cut: DataCut) -> None:
    """Raise ``ValueError`` if the last attempt is > 10 min before the requested cut (D-032 11).

    Only ``run_protocol`` calls it. ``make series`` (``build_series``) and ``dataset_cadence`` do
    not (D-032 11 requires it only for the protocol): they cut at the last attempt available.
    """
    silence = cut.requested_utc - cut.last_fetch_utc
    if silence > MAX_COLLECTOR_SILENCE:
        raise ValueError(
            f"the last collector attempt ({cut.last_fetch_utc.isoformat()}) is {silence} before "
            f"the requested cut {cut.requested_utc.isoformat()} (more than "
            f"{MAX_COLLECTOR_SILENCE}): a collector outage at the end of the period would be "
            "hidden (D-032 11). Sync the database and rerun; do not move --until back to pass "
            "this check: the protocol pass runs with --period development_end and no --until "
            "(manifest requested_until_source = periods.yaml:development_end)"
        )
