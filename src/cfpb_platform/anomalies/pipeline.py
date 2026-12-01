"""End-to-end steps run by the Dagster assets, written against a DuckDB connection.

Each function reads what it needs from the warehouse, does the work in
memory, and writes its anomaly.* table. The assets only open connections
and attach metadata, so tests can call these directly on a temp database.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

import duckdb
import numpy as np

from . import detect, lag, scope, store, synthetic
from .series import Series, build_series, load_daily_counts

TRUNCATED_SQL = """
SELECT day FROM meta.ingest_day_log
QUALIFY row_number() OVER (PARTITION BY day ORDER BY loaded_at DESC) = 1 AND truncated
"""


def now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def truncated_days(con: duckdb.DuckDBPyConnection) -> set[date]:
    """Days whose most recent load hit the per-day cap (a later full load clears it)."""
    return {r[0] for r in con.execute(TRUNCATED_SQL).fetchall()}


def compute_lag_curve(con, now: datetime | None = None) -> tuple[list[lag.LagPoint], int]:
    now = now or now_utc()
    curve = lag.completeness_curve(lag.load_observations(con))
    n = lag.settle_days(curve)
    store.write_lag_curve(con, curve, n, now)
    return curve, n


def read_settle_days(con) -> int:
    row = con.execute("SELECT max(settle_days) FROM anomaly.lag_curve").fetchone()
    return int(row[0]) if row and row[0] is not None else lag.DEFAULT_SETTLE_DAYS


def load_series(con) -> tuple[list[date], list[Series]]:
    days, rows = load_daily_counts(con)
    return days, build_series(days, rows)


def compute_scope(con, min_mean_per_day: float = scope.DEFAULT_MIN_MEAN_PER_DAY,
                  now: datetime | None = None) -> tuple[list[scope.ScopeDecision], dict]:
    _, series = load_series(con)
    decisions = scope.decide_all(series, min_mean_per_day)
    store.write_scope(con, decisions, min_mean_per_day, now or now_utc())
    return decisions, scope.coverage(series, decisions)


def compute_flags(con, method: str, today: date, settle_days: int | None = None,
                  now: datetime | None = None) -> dict:
    """Score every in-scope series, rewrite anomaly.flags, and summarise what's new."""
    now = now or now_utc()
    store.ensure(con)
    had_flags_before = con.execute("SELECT count(*) FROM anomaly.flags").fetchone()[0] > 0
    n_settle = settle_days if settle_days is not None else read_settle_days(con)
    scored = {d.series_id for d in store.read_scope(con) if d.scored}
    days, series = load_series(con)
    trunc = truncated_days(con)
    eligible = detect.eligible_mask(days, today, n_settle, trunc)

    flags, meta = [], {}
    for s in series:
        if s.series_id not in scored:
            continue
        meta[s.series_id] = (s.level, s.company, s.product)
        flags += detect.flag_series(s, days, method, eligible, trunc)
    new = store.write_flags(con, flags, meta, method, now)
    new_high = con.execute(
        "SELECT series_id, day, observed, expected, z FROM anomaly.flags "
        "WHERE severity = 'high' AND first_flagged_at = ? ORDER BY z DESC", [now]).fetchall()
    last_scored = max((d for d, ok in zip(days, eligible) if ok), default=None)
    return {
        "method": method, "settle_days": n_settle, "series_scored": len(meta),
        "flags": len(flags), "high": sum(f.severity == "high" for f in flags),
        "new_flags": new, "new_high": [list(map(str, r)) for r in new_high],
        "first_run": not had_flags_before, "truncated_days_excluded": len(trunc),
        "last_scored_day": str(last_scored) if last_scored else None,
    }


def run_eval(con, today: date, target_fpr: float = 0.005, seed: int = 7,
             methods=("robust_z", "stl"), min_mean_per_day: float | None = None,
             workers: int = 1, now: datetime | None = None) -> dict:
    """Synthetic-spike evaluation of both methods on every in-scope series.

    `min_mean_per_day` evaluates a wider scope than the one in force (e.g. 2/day)
    so the results show where detection stops being useful; by default it uses
    anomaly.series_scope as is.
    """
    days, series = load_series(con)
    if min_mean_per_day is None:
        decisions = {d.series_id: d for d in store.read_scope(con) if d.scored}
    else:
        decisions = {d.series_id: d for d in scope.decide_all(series, min_mean_per_day) if d.scored}
    trunc = truncated_days(con)
    eligible = detect.eligible_mask(days, today, read_settle_days(con), trunc)
    picked = [s for s in series if s.series_id in decisions]
    ys = [detect.apply_missing(s.counts, days, trunc) for s in picked]
    means = [decisions[s.series_id].mean_per_day for s in picked]

    rows, thresholds = [], {}
    for m in methods:
        res = synthetic.evaluate(ys, means, eligible, m, target_fpr=target_fpr, seed=seed,
                                 workers=workers)
        thresholds[m] = res.threshold
        rows += res.rows
    store.write_eval(con, rows, thresholds, target_fpr, now or now_utc())
    return {"thresholds": thresholds, "rows": rows, "series": len(picked),
            "scoreable_days": int(np.sum(eligible))}
