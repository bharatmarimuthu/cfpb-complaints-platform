"""How long a day's complaint count takes to settle.

CFPB keeps adding complaints to a day for about two weeks after it ends, so
a recent day always looks low. Scoring it would hide spikes and invent dips.
We score a day only once it is at least `settle_days` old.

The curve comes from meta.ingest_day_log. Every daily run re-pulls the last
couple of weeks and records the API's reported total for each day, so a day
has one observation per run, at increasing ages. Completeness at age k is
(total seen at age k) / (total at that day's oldest observation).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np

DEFAULT_SETTLE_DAYS = 15
TARGET_COMPLETENESS = 0.95
MIN_DAYS_PER_AGE = 3      # an age needs this many days observed to count
MIN_FINAL_AGE = 14        # a day's "final" observation must be at least this old
MIN_SETTLE, MAX_SETTLE = 7, 28

OBSERVATIONS_SQL = """
SELECT d.day, cast(r.started_at AS date) AS as_of, max(d.reported_total) AS total
FROM meta.ingest_day_log d JOIN meta.ingest_runs r USING (run_id)
WHERE r.status = 'success' AND NOT d.truncated AND d.reported_total IS NOT NULL
GROUP BY 1, 2
"""


@dataclass
class LagPoint:
    age_days: int
    days_observed: int
    median_completeness: float
    p10_completeness: float


def load_observations(con: duckdb.DuckDBPyConnection) -> list[tuple[date, date, int]]:
    return con.execute(OBSERVATIONS_SQL).fetchall()


def completeness_curve(observations: list[tuple[date, date, int]],
                       min_final_age: int = MIN_FINAL_AGE) -> list[LagPoint]:
    """One point per age (days since the complaint day), from repeated observations."""
    by_day: dict[date, list[tuple[int, int]]] = {}
    for day, as_of, total in observations:
        age = (as_of - day).days
        if age >= 0:
            by_day.setdefault(day, []).append((age, total))

    ratios: dict[int, list[float]] = {}
    for obs in by_day.values():
        final_age, final = max(obs)
        if final_age < min_final_age or not final:
            continue
        for age, total in obs:
            if age < final_age:
                ratios.setdefault(age, []).append(total / final)

    return [LagPoint(k, len(r), float(np.median(r)), float(np.quantile(r, 0.1)))
            for k, r in sorted(ratios.items())]


def settle_days(curve: list[LagPoint], target: float = TARGET_COMPLETENESS,
                min_days: int = MIN_DAYS_PER_AGE, default: int = DEFAULT_SETTLE_DAYS) -> int:
    """Smallest age from which every well-measured age is at least `target` complete.

    Falls back to `default` when no well-measured age qualifies, and is clamped
    to [MIN_SETTLE, MAX_SETTLE] so a thin curve can't produce something silly.
    """
    measured = [p for p in curve if p.days_observed >= min_days]
    for i, p in enumerate(measured):
        if all(q.median_completeness >= target for q in measured[i:]):
            return int(min(max(p.age_days, MIN_SETTLE), MAX_SETTLE))
    return default
