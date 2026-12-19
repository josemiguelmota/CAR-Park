"""D-032 10 (7a): a series whose F never changes in the cut development period is excluded by rule.

* The rule is general (not by name or guid): no change of ``free`` in any step of the cut period
  -> out of ``main_analysis_guids`` with reason ``no_change_in_development``. Only values inside
  [0, K] count as a change (D-035 7, coherent with D-027 b).
* A series without any datum has its own reason ``no_data`` (D-035 7, m-4 of the D-034 review).
* The ``verified_source_failure`` list (Los Cisnes, Plaza Estacion, by guid; D-024, D-026) stays
  as a separate reason.
* For a no-change series q2 is identically 0 with the mark "not identifiable": no default activity
  window is used, and the protocol output records it.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

from carpark.data.grid import GridStep
from carpark.data.reader import SectionMetadata
from carpark.protocol import validez_series
from carpark.protocol.validez_series import (
    LOS_CISNES_GUID,
    NO_CHANGE_REASON,
    NO_DATA_REASON,
    VERIFIED_SOURCE_FAILURE_REASON,
    exclusion_reasons,
    main_analysis_guids_from_bundle,
)

_BASE = datetime(2026, 12, 6, 0, 0, tzinfo=UTC)
_CONST = "aaaaaaaa-0000-0000-0000-000000000001"
_ONE_CHANGE = "aaaaaaaa-0000-0000-0000-000000000002"
_HOLES = "aaaaaaaa-0000-0000-0000-000000000003"


def _step(i: int, free: int | None, total: int = 2) -> GridStep:
    empty = free is None
    return GridStep(
        grid_utc=_BASE + timedelta(minutes=5 * i),
        last_modified=None if empty else _BASE + timedelta(minutes=5 * i, seconds=6),
        fetched_utc=None if empty else _BASE + timedelta(minutes=5 * i, seconds=55),
        total=None if empty else total,
        free=free,
        y=None if free is None else free / total,
        inferred=False,
        out_of_range=False,
        is_empty=empty,
        n_obs=0 if empty else 1,
    )


def _series(values: list[int | None]) -> list[GridStep]:
    return [_step(i, v) for i, v in enumerate(values)]


def test_constant_series_is_excluded_by_rule() -> None:
    steps = {_CONST: _series([2] * 500), _ONE_CHANGE: _series([2] * 250 + [1] * 250)}
    assert exclusion_reasons(_CONST, steps[_CONST]) == [NO_CHANGE_REASON]
    assert main_analysis_guids_from_bundle(steps) == {_ONE_CHANGE}


def test_a_single_change_is_enough_to_enter() -> None:
    values: list[int | None] = [2] * 499 + [1]  # one change, in the last step
    assert exclusion_reasons(_ONE_CHANGE, _series(values)) == []


def test_holes_do_not_count_as_changes_and_a_change_across_a_hole_counts() -> None:
    flat_with_holes: list[int | None] = [2, None, None, 2, 2, None, 2]
    assert exclusion_reasons(_HOLES, _series(flat_with_holes)) == [NO_CHANGE_REASON]
    across: list[int | None] = [2, None, None, 1]
    assert exclusion_reasons(_HOLES, _series(across)) == []


def test_out_of_range_values_are_not_changes() -> None:
    """D-035 7: only values inside [0, K] count as a change (D-027 b)."""
    one_negative = _series([2] * 200 + [-1] + [2] * 200)
    one_negative[200] = replace(one_negative[200], out_of_range=True)
    assert exclusion_reasons(_CONST, one_negative) == [NO_CHANGE_REASON]
    above_k = _series([2] * 10 + [5] + [2] * 10)  # K = 2: F = 5 is out of range
    above_k[10] = replace(above_k[10], out_of_range=True)
    assert exclusion_reasons(_CONST, above_k) == [NO_CHANGE_REASON]
    only_out = [replace(s, out_of_range=True) for s in _series([-1, -2, -1])]
    assert exclusion_reasons(_CONST, only_out) == [NO_CHANGE_REASON]  # data, none in range
    in_range_change = _series([2] * 10 + [-1] + [1] * 10)
    in_range_change[10] = replace(in_range_change[10], out_of_range=True)
    assert exclusion_reasons(_ONE_CHANGE, in_range_change) == []
    assert main_analysis_guids_from_bundle({_CONST: one_negative}) == set()


def test_series_without_any_datum_is_excluded_with_its_own_reason() -> None:
    """m-4 (D-034 review): a series without any datum is labelled ``no_data``, not no-change."""
    assert exclusion_reasons(_HOLES, _series([None, None, None])) == [NO_DATA_REASON]
    assert exclusion_reasons(_HOLES, []) == [NO_DATA_REASON]
    assert exclusion_reasons(LOS_CISNES_GUID, _series([None, None])) == [
        VERIFIED_SOURCE_FAILURE_REASON, NO_DATA_REASON,
    ]
    assert main_analysis_guids_from_bundle({_HOLES: _series([None] * 3)}) == set()


def test_protocol_output_reports_no_data_apart_from_no_change() -> None:
    payload = validez_series.compute_group({_HOLES: _series([None] * 5)}, {})
    row = payload["value"][0]
    assert row["exclusion_reasons"] == [NO_DATA_REASON]
    assert row["no_data"] is True
    assert row["no_change_in_development"] is False
    assert row["has_change_in_development"] is False
    assert payload["excluded"] == {_HOLES: [NO_DATA_REASON]}
    assert payload["q2_not_identifiable"] == [_HOLES]


def test_verified_failure_is_a_separate_reason() -> None:
    moving = _series([150, 151, 150, 152])
    assert exclusion_reasons(LOS_CISNES_GUID, moving) == [VERIFIED_SOURCE_FAILURE_REASON]
    frozen = _series([155] * 10)
    assert exclusion_reasons(LOS_CISNES_GUID, frozen) == [
        VERIFIED_SOURCE_FAILURE_REASON, NO_CHANGE_REASON,
    ]
    assert main_analysis_guids_from_bundle({LOS_CISNES_GUID: moving}) == set()


def test_protocol_output_records_reason_and_q2_not_identifiable() -> None:
    steps = {
        _CONST: _series([2] * 300),
        _ONE_CHANGE: _series([2] * 150 + [1] * 150),
        LOS_CISNES_GUID: _series([155] * 300),
    }
    md = {
        _CONST: SectionMetadata(
            _CONST, "La Plata PMR", "parking", '["accessible"]', "parkingsetas"
        ),
    }
    payload = validez_series.compute_group(steps, md)
    rows = {r["section_guid"]: r for r in payload["value"]}

    const = rows[_CONST]
    assert const["excluded_from_main"] is True
    assert const["exclusion_reasons"] == [NO_CHANGE_REASON]
    assert const["no_change_in_development"] is True
    assert const["no_data"] is False
    assert const["verified_source_failure"] is False
    assert const["has_change_in_development"] is False
    assert const["q2"] == "0 (not identifiable: F never changes; no default activity window)"

    moving = rows[_ONE_CHANGE]
    assert moving["excluded_from_main"] is False
    assert moving["exclusion_reasons"] == []
    assert moving["has_change_in_development"] is True

    cisnes = rows[LOS_CISNES_GUID]
    assert cisnes["exclusion_reasons"] == [VERIFIED_SOURCE_FAILURE_REASON, NO_CHANGE_REASON]
    assert cisnes["has_change_in_development"] is False

    assert payload["main_analysis_guids"] == [_ONE_CHANGE]
    assert payload["excluded"] == {
        _CONST: [NO_CHANGE_REASON],
        LOS_CISNES_GUID: [VERIFIED_SOURCE_FAILURE_REASON, NO_CHANGE_REASON],
    }
    assert payload["q2_not_identifiable"] == sorted([_CONST, LOS_CISNES_GUID])


def test_validity_window_and_q2_identifiability_are_declared_apart() -> None:
    """m-8 (D-036 review): the fixed 08-22 window of the long frozen runs is a validity rule, not
    the q2 window; the per-series q2 identifiability of the main analysis is in horario_actividad
    (D-037 2), this group only marks the no-change series."""
    payload = validez_series.compute_group({}, {})
    assert "08-22" in payload["frozen_runs_window_note"]
    assert "not the q2 activity window" in payload["frozen_runs_window_note"]
    assert "horario_actividad" in payload["has_change_in_development_note"]
    assert "D-037 2" in payload["has_change_in_development_note"]


def test_validez_no_longer_emits_the_ambiguous_q2_identifiable_name() -> None:
    # D-038 6: the field of validez_series is renamed (it collided with D-037 2's field).
    payload = validez_series.compute_group({"x": _series([1, 1, 2])}, {})
    assert all("q2_identifiable" not in row for row in payload["value"])
    assert "q2_identifiable_note" not in payload
