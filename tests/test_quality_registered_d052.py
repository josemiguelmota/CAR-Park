"""D-052: the q1 window (60 min) and the q4 minimum history (3 days) are registered.

The other three quality parameters (q2 activity hours, q4 max score, q6 stuck minutes) stay
provisional here; they are not touched by D-052.
"""
from __future__ import annotations

from carpark import quality
from carpark.protocol import maximo_q4
from carpark.quality import detectors
from carpark.quality.detectors import QualityConfig


def test_registered_constants_keep_their_values() -> None:
    assert detectors.Q1_WINDOW_MIN == 60
    assert detectors.Q4_MIN_HISTORY_DAYS == 3
    assert quality.Q1_WINDOW_MIN == 60
    assert quality.Q4_MIN_HISTORY_DAYS == 3


def test_old_provisional_names_are_gone() -> None:
    for name in ("Q1_WINDOW_MIN_PROVISIONAL", "Q4_MIN_HISTORY_DAYS_PROVISIONAL"):
        assert not hasattr(detectors, name)
        assert not hasattr(quality, name)
        assert name not in detectors.__all__
        assert name not in quality.__all__


def test_provisional_config_no_longer_flags_registered_params() -> None:
    cfg = QualityConfig.provisional()
    assert "q1_window_min" not in cfg.provisional_params
    assert "q4_min_history_days" not in cfg.provisional_params
    assert cfg.provisional_params == frozenset(
        {"q2_activity_hours", "q4_max_score", "q6_stuck_min"}
    )
    assert cfg.q1_window_min == 60
    assert cfg.q4_min_history_days == 3


def test_maximo_q4_note_does_not_call_min_history_provisional() -> None:
    payload = maximo_q4.compute_group({}, provisional=False)
    assert "PROVISIONAL" not in payload["justification"]
    assert "D-052" in payload["justification"]
    assert payload["components"]["min_history"] == 3
