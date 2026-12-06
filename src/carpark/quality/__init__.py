"""Data-quality detectors q1-q6 (spec § "Vector de calidad q")."""

from carpark.quality.detectors import (
    Q1_WINDOW_MIN_PROVISIONAL,
    Q2_ACTIVITY_HOURS_PROVISIONAL,
    Q4_MAX_SCORE_PROVISIONAL,
    Q4_MIN_HISTORY_DAYS_PROVISIONAL,
    Q6_STUCK_MIN_PROVISIONAL,
    QualityConfig,
    QualityVector,
    compute_quality,
    q1_absence,
    q2_frozen,
    q3_delay,
    q4_anomaly,
    q5_incoherence,
    q6_invalid,
    q6_state2,
    q6_stuck,
)

__all__ = [
    "Q1_WINDOW_MIN_PROVISIONAL",
    "Q2_ACTIVITY_HOURS_PROVISIONAL",
    "Q4_MAX_SCORE_PROVISIONAL",
    "Q4_MIN_HISTORY_DAYS_PROVISIONAL",
    "Q6_STUCK_MIN_PROVISIONAL",
    "QualityConfig",
    "QualityVector",
    "compute_quality",
    "q1_absence",
    "q2_frozen",
    "q3_delay",
    "q4_anomaly",
    "q5_incoherence",
    "q6_invalid",
    "q6_state2",
    "q6_stuck",
]
