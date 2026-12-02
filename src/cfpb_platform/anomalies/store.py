"""DuckDB tables for Phase 7, in the `anomaly` schema.

- anomaly.lag_curve: completeness by age, plus the settle_days it implies
- anomaly.series_scope: every series, scored or not, with the reason
- anomaly.flags: spike flags. Rewritten each run, but first_flagged_at
  survives, so "new since the last run" is a plain filter (Phase 8 and the
  WARN check both use it).
- anomaly.eval: synthetic-spike results per method, size, duration, volume bucket.
  Keeps the latest run for each target false-positive rate, so the medium
  (0.5%) and high (0.1%) calibrations sit side by side.
"""
from __future__ import annotations

from datetime import datetime

import duckdb

from .detect import Flag
from .lag import LagPoint
from .scope import ScopeDecision

STORE_SQL = """
CREATE SCHEMA IF NOT EXISTS anomaly;

CREATE TABLE IF NOT EXISTS anomaly.lag_curve (
    age_days             INTEGER NOT NULL,
    days_observed        INTEGER NOT NULL,
    median_completeness  DOUBLE NOT NULL,
    p10_completeness     DOUBLE NOT NULL,
    settle_days          INTEGER NOT NULL,     -- same on every row: the N in use
    computed_at          TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS anomaly.series_scope (
    series_id         VARCHAR PRIMARY KEY,
    level             VARCHAR NOT NULL,        -- company_product | product | total
    company           VARCHAR,
    product           VARCHAR,
    scored            BOOLEAN NOT NULL,
    reason            VARCHAR NOT NULL,        -- 'scored' or why it was skipped
    mean_per_day      DOUBLE NOT NULL,         -- over the last ~6 months
    total_complaints  BIGINT NOT NULL,
    min_mean_per_day  DOUBLE NOT NULL,         -- threshold in force
    computed_at       TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS anomaly.flags (
    series_id         VARCHAR NOT NULL,
    level             VARCHAR NOT NULL,
    company           VARCHAR,
    product           VARCHAR,
    day               DATE NOT NULL,
    observed          INTEGER NOT NULL,
    expected          DOUBLE NOT NULL,
    z                 DOUBLE NOT NULL,
    severity          VARCHAR NOT NULL,        -- medium | high
    method            VARCHAR NOT NULL,
    first_flagged_at  TIMESTAMP NOT NULL,
    PRIMARY KEY (series_id, day)
);

CREATE TABLE IF NOT EXISTS anomaly.eval (
    method        VARCHAR NOT NULL,
    threshold     DOUBLE NOT NULL,
    target_fpr    DOUBLE NOT NULL,
    size          DOUBLE NOT NULL,
    duration      INTEGER NOT NULL,
    bucket        VARCHAR NOT NULL,
    recall        DOUBLE,
    precision     DOUBLE,
    fpr           DOUBLE,
    event_recall  DOUBLE,
    injected_days INTEGER,
    events        INTEGER,
    evaluated_at  TIMESTAMP NOT NULL
);
"""


def ensure(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(STORE_SQL)


def _insert(con, sql: str, rows: list[tuple]) -> None:
    """executemany refuses an empty list; nothing to insert is a normal case (e.g. no flags)."""
    if rows:
        con.executemany(sql, rows)


def write_lag_curve(con, curve: list[LagPoint], settle_days: int, now: datetime) -> None:
    ensure(con)
    con.execute("DELETE FROM anomaly.lag_curve")
    _insert(con, "INSERT INTO anomaly.lag_curve VALUES (?, ?, ?, ?, ?, ?)",
            [(p.age_days, p.days_observed, p.median_completeness, p.p10_completeness,
              settle_days, now) for p in curve])


def write_scope(con, decisions: list[ScopeDecision], min_mean_per_day: float, now: datetime) -> None:
    ensure(con)
    con.execute("DELETE FROM anomaly.series_scope")
    _insert(con, "INSERT INTO anomaly.series_scope VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(d.series_id, d.level, d.company, d.product, d.scored, d.reason, d.mean_per_day,
          d.total_complaints, min_mean_per_day, now) for d in decisions])


def read_scope(con) -> list[ScopeDecision]:
    rows = con.execute("SELECT series_id, level, company, product, scored, reason, mean_per_day, "
                       "total_complaints FROM anomaly.series_scope").fetchall()
    return [ScopeDecision(*r) for r in rows]


def write_flags(con, flags: list[Flag], meta: dict[str, tuple[str, str | None, str | None]],
                method: str, now: datetime) -> int:
    """Replace the flags, keeping first_flagged_at for flags seen before. Returns how many are new."""
    ensure(con)
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute("CREATE OR REPLACE TEMP TABLE new_flags AS SELECT * FROM anomaly.flags LIMIT 0")
        _insert(con, "INSERT INTO new_flags VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(f.series_id, *meta[f.series_id], f.day, f.observed, f.expected, f.z, f.severity,
              method, now) for f in flags])
        new = con.execute("""
            SELECT count(*) FROM new_flags n
            WHERE NOT EXISTS (SELECT 1 FROM anomaly.flags o
                              WHERE o.series_id = n.series_id AND o.day = n.day)""").fetchone()[0]
        con.execute("""
            UPDATE new_flags n SET first_flagged_at = o.first_flagged_at
            FROM anomaly.flags o WHERE o.series_id = n.series_id AND o.day = n.day""")
        con.execute("DELETE FROM anomaly.flags")
        con.execute("INSERT INTO anomaly.flags SELECT * FROM new_flags")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return int(new)


def write_eval(con, rows: list[dict], thresholds: dict[str, float], target_fpr: float,
               now: datetime) -> None:
    """Replace the results for this target_fpr only; runs at other rates are kept."""
    ensure(con)
    con.execute("DELETE FROM anomaly.eval WHERE target_fpr = ?", [target_fpr])
    _insert(con, "INSERT INTO anomaly.eval VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(r["method"], thresholds[r["method"]], target_fpr, r["size"], r["duration"], r["bucket"],
          r["recall"], r["precision"], r["fpr"], r["event_recall"], r["injected_days"],
          r["events"], now) for r in rows])



def import_eval_csv(con, path: str) -> int:
    """Load an eval run saved as CSV (logs/eval/*.csv) into anomaly.eval,
    replacing any run at the same target_fpr. Returns the rows loaded."""
    ensure(con)
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute("CREATE OR REPLACE TEMP TABLE eval_csv AS "
                    "SELECT * FROM read_csv(?, header = true, columns = {"
                    "'method': 'VARCHAR', 'threshold': 'DOUBLE', 'target_fpr': 'DOUBLE', "
                    "'size': 'DOUBLE', 'duration': 'INTEGER', 'bucket': 'VARCHAR', "
                    "'recall': 'DOUBLE', 'precision': 'DOUBLE', 'fpr': 'DOUBLE', "
                    "'event_recall': 'DOUBLE', 'injected_days': 'INTEGER', 'events': 'INTEGER', "
                    "'evaluated_at': 'TIMESTAMP'})", [path])
        con.execute("DELETE FROM anomaly.eval WHERE target_fpr IN (SELECT DISTINCT target_fpr FROM eval_csv)")
        con.execute("INSERT INTO anomaly.eval SELECT * FROM eval_csv")
        n = con.execute("SELECT count(*) FROM eval_csv").fetchone()[0]
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return int(n)


if __name__ == "__main__":
    # One-off: python -m cfpb_platform.anomalies.store data/warehouse.duckdb logs/eval/x.csv
    import sys

    db, *csvs = sys.argv[1:]
    with duckdb.connect(db) as c:
        for f in csvs:
            print(f"{f}: {import_eval_csv(c, f)} rows")
