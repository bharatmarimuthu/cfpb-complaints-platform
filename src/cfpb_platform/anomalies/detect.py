"""Turn baseline scores into spike flags.

Spikes only, never drops. A day is eligible to be scored when:
- it is at least `settle_days` old, so its count has mostly arrived (lag.py);
- its ingest load wasn't truncated, so its count is complete.

Severity needs a z-score over the threshold AND a minimum excess in
complaints, so a quiet series can't raise a high flag on a handful of extras.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .baseline import score
from .series import Series

# Thresholds per method, chosen on the synthetic evaluation so both methods
# sit at about the same false-positive rate (README Phase 7).
THRESHOLDS = {
    "robust_z": {"medium": 4.0, "high": 6.0},
    "stl": {"medium": 4.0, "high": 6.0},
}
MIN_EXCESS = {"medium": 3, "high": 10}


@dataclass
class Flag:
    series_id: str
    day: date
    observed: int
    expected: float
    z: float
    severity: str


def eligible_mask(days: list[date], today: date, settle_days: int,
                  truncated_days: set[date] = frozenset()) -> np.ndarray:
    """True for days old enough to have settled and not truncated."""
    cutoff = today - timedelta(days=settle_days)
    return np.array([d <= cutoff and d not in truncated_days for d in days], dtype=bool)


def apply_missing(y: np.ndarray, days: list[date], truncated_days: set[date]) -> np.ndarray:
    """Truncated days become NaN: kept out of baselines and never scored."""
    y = np.asarray(y, dtype=float).copy()
    for i, d in enumerate(days):
        if d in truncated_days:
            y[i] = np.nan
    return y


def severity(observed: float, expected: float, z: float, method: str) -> str | None:
    if not np.isfinite(z):
        return None
    t = THRESHOLDS[method]
    excess = observed - expected
    if z >= t["high"] and excess >= MIN_EXCESS["high"]:
        return "high"
    if z >= t["medium"] and excess >= MIN_EXCESS["medium"]:
        return "medium"
    return None


def flag_series(s: Series, days: list[date], method: str, eligible: np.ndarray,
                truncated_days: set[date] = frozenset()) -> list[Flag]:
    y = apply_missing(s.counts, days, truncated_days)
    expected, z = score(y, method, only=eligible)
    flags = []
    for i in np.flatnonzero(eligible & np.isfinite(z)):
        sev = severity(y[i], expected[i], z[i], method)
        if sev:
            flags.append(Flag(s.series_id, days[i], int(y[i]), round(float(expected[i]), 2),
                              round(float(z[i]), 2), sev))
    return flags
