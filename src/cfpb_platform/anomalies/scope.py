"""Which series get scored, and why the others don't.

Plain per-series Poisson isn't used. Two reasons:
- High-volume series are overdispersed: day-to-day variance is far above the
  mean, so a Poisson test would flag most days.
- On tiny series even a "significant" flag is 2 complaints instead of 0.
  That says nothing about a company.

So: score company x product series that clear a volume threshold, plus the
product and total rollups (same threshold). Everything else goes to the
scope report with a reason.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .series import Series

BUREAUS = (
    "EQUIFAX, INC.",
    "Experian Information Solutions Inc.",
    "TRANSUNION INTERMEDIATE HOLDINGS, INC.",
)

# Picked from the 12-month backfill; see the README Phase 7 coverage table.
DEFAULT_MIN_MEAN_PER_DAY = 5.0
VOLUME_LOOKBACK_DAYS = 182   # volume is judged on the last ~6 months
MIN_HISTORY_DAYS = 84        # enough for 8 same-weekday points or one STL window
INACTIVE_DAYS = 28           # no complaints in this long = series has gone quiet


@dataclass
class ScopeDecision:
    series_id: str
    level: str
    company: str | None
    product: str | None
    scored: bool
    reason: str               # 'scored' or why it was skipped
    mean_per_day: float
    total_complaints: int


def decide(s: Series, min_mean_per_day: float = DEFAULT_MIN_MEAN_PER_DAY) -> ScopeDecision:
    y = np.nan_to_num(s.counts)
    recent = y[-VOLUME_LOOKBACK_DAYS:]
    mean = float(recent.mean()) if len(recent) else 0.0
    nonzero = np.flatnonzero(y > 0)

    if len(nonzero) == 0:
        reason = "no_complaints"
    elif len(y) - nonzero[0] < MIN_HISTORY_DAYS:
        reason = "too_little_history"
    elif len(y) - 1 - nonzero[-1] >= INACTIVE_DAYS:
        reason = "inactive"
    elif mean < min_mean_per_day:
        reason = "below_volume_threshold"
    else:
        reason = "scored"
    return ScopeDecision(s.series_id, s.level, s.company, s.product, reason == "scored",
                         reason, round(mean, 3), int(y.sum()))


def decide_all(series: list[Series], min_mean_per_day: float = DEFAULT_MIN_MEAN_PER_DAY) -> list[ScopeDecision]:
    return [decide(s, min_mean_per_day) for s in series]


def coverage(series: list[Series], decisions: list[ScopeDecision]) -> dict:
    """Share of company x product complaint volume in scored series, with and without the bureaus."""
    scored = {d.series_id for d in decisions if d.scored}
    cp = [s for s in series if s.level == "company_product"]

    def share(subset):
        total = sum(s.total for s in subset)
        hit = sum(s.total for s in subset if s.series_id in scored)
        return round(hit / total, 4) if total else 0.0

    non_bureau = [s for s in cp if s.company not in BUREAUS]
    return {
        "company_product_series": len(cp),
        "scored_company_product_series": sum(1 for s in cp if s.series_id in scored),
        "volume_share_scored": share(cp),
        "volume_share_scored_excl_bureaus": share(non_bureau),
    }
