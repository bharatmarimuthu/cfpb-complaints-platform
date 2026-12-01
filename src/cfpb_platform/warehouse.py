"""DuckDB warehouse: schema setup and idempotent loads into the raw layer.

The raw layer stores each complaint exactly as the API returned it (as JSON),
plus a few columns for keys and bookkeeping. Typing and cleaning happen later
in dbt. Keeping raw data untouched means we can always rebuild downstream
tables if a transformation turns out to be wrong.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb

SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS meta;

CREATE TABLE IF NOT EXISTS raw.complaints (
    complaint_id      VARCHAR PRIMARY KEY,
    date_received     DATE,
    record_hash       VARCHAR NOT NULL,   -- sha256 of the record; detects changes
    raw_json          JSON NOT NULL,
    first_ingested_at TIMESTAMP NOT NULL,
    last_updated_at   TIMESTAMP NOT NULL  -- last time the content actually changed
);

CREATE TABLE IF NOT EXISTS meta.ingest_runs (
    run_id       VARCHAR PRIMARY KEY,
    started_at   TIMESTAMP NOT NULL,
    finished_at  TIMESTAMP,
    status       VARCHAR NOT NULL,        -- running | success | failed
    window_start DATE,
    window_end   DATE,
    fetched      BIGINT DEFAULT 0,
    inserted     BIGINT DEFAULT 0,
    updated      BIGINT DEFAULT 0,
    error        VARCHAR
);

CREATE TABLE IF NOT EXISTS meta.ingest_day_log (
    run_id         VARCHAR NOT NULL,
    day            DATE NOT NULL,
    fetched        BIGINT NOT NULL,
    reported_total BIGINT,
    inserted       BIGINT NOT NULL,
    updated        BIGINT NOT NULL,
    truncated      BOOLEAN NOT NULL,
    loaded_at      TIMESTAMP NOT NULL
);

-- Added in Phase 7. CFPB removes some complaints from the public data after
-- publishing them; upserts alone would keep them forever. A complaint is
-- marked removed when a complete re-pull of its day no longer returns it,
-- and un-marked if it comes back. Staging filters removed rows out.
ALTER TABLE raw.complaints ADD COLUMN IF NOT EXISTS removed_at TIMESTAMP;
ALTER TABLE meta.ingest_day_log ADD COLUMN IF NOT EXISTS removed BIGINT DEFAULT 0;
"""

# Refuse to mark more than this share of a day as removed in one pull (if it's
# also more than MAX_REMOVED_ROWS rows): a sudden mass removal is more likely an
# API glitch than CFPB pulling a fifth of a day's complaints.
MAX_REMOVED_SHARE = 0.2
MAX_REMOVED_ROWS = 50


def connect(db_path: str) -> duckdb.DuckDBPyConnection:
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(db_path)
    con.execute(SCHEMA_SQL)
    return con


def now_utc() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def record_hash(record: dict) -> str:
    # sort_keys makes the hash stable regardless of field order in the response
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _to_rows(records: list[dict]) -> list[tuple]:
    rows = []
    for r in records:
        cid = r.get("complaint_id")
        if cid is None:
            continue  # can't key it; quality checks in later phases will catch gaps
        received = (r.get("date_received") or "")[:10] or None  # API may send a full timestamp
        rows.append((str(cid), received, record_hash(r), json.dumps(r)))
    return rows


def upsert_complaints(con: duckdb.DuckDBPyConnection, records: list[dict]) -> tuple[int, int]:
    """Load records into raw.complaints. Returns (inserted, updated).

    Idempotent: loading the same records twice changes nothing.
    A row is only rewritten when its content hash changes.
    """
    rows = _to_rows(records)
    if not rows:
        return 0, 0

    ts = now_utc()
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute("""
            CREATE OR REPLACE TEMP TABLE incoming (
                complaint_id VARCHAR, date_received DATE, record_hash VARCHAR, raw_json JSON
            )""")
        con.executemany("INSERT INTO incoming VALUES (?, ?, ?, ?)", rows)

        # Pages can overlap if data shifts mid-pagination; keep one copy per id.
        con.execute("""
            CREATE OR REPLACE TEMP TABLE incoming_dedup AS
            SELECT * FROM incoming
            QUALIFY row_number() OVER (PARTITION BY complaint_id ORDER BY record_hash) = 1
        """)

        inserted = con.execute("""
            SELECT count(*) FROM incoming_dedup i
            WHERE NOT EXISTS (SELECT 1 FROM raw.complaints c WHERE c.complaint_id = i.complaint_id)
        """).fetchone()[0]
        updated = con.execute("""
            SELECT count(*) FROM incoming_dedup i
            JOIN raw.complaints c USING (complaint_id)
            WHERE c.record_hash <> i.record_hash OR c.removed_at IS NOT NULL
        """).fetchone()[0]

        con.execute("""
            INSERT INTO raw.complaints
            SELECT complaint_id, date_received, record_hash, raw_json, ?, ?, NULL
            FROM incoming_dedup
            ON CONFLICT (complaint_id) DO UPDATE SET
                date_received   = excluded.date_received,
                record_hash     = excluded.record_hash,
                raw_json        = excluded.raw_json,
                last_updated_at = excluded.last_updated_at,
                removed_at      = NULL           -- it's back in the API
            WHERE raw.complaints.record_hash <> excluded.record_hash
               OR raw.complaints.removed_at IS NOT NULL
        """, [ts, ts])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return inserted, updated


def mark_removed(con: duckdb.DuckDBPyConnection, day: date, present_ids: list[str]) -> int:
    """Mark complaints dated `day` that a complete pull of `day` didn't return. Returns how many.

    Only call this after a complete pull: not truncated, and the fetched count
    equals the API's reported total. Marking bumps last_updated_at, so dbt's
    incremental fact model picks the change up.
    """
    ts = now_utc()
    con.execute("CREATE OR REPLACE TEMP TABLE present (complaint_id VARCHAR)")
    if present_ids:
        con.executemany("INSERT INTO present VALUES (?)", [(str(i),) for i in present_ids])
    candidates, live = con.execute("""
        SELECT count(*) FILTER (WHERE p.complaint_id IS NULL), count(*)
        FROM raw.complaints c LEFT JOIN present p USING (complaint_id)
        WHERE c.date_received = ? AND c.removed_at IS NULL
    """, [day]).fetchone()
    if candidates == 0:
        return 0
    if candidates > MAX_REMOVED_ROWS and candidates > MAX_REMOVED_SHARE * live:
        raise RemovalGuardError(
            f"{day}: a complete pull is missing {candidates} of {live} stored complaints; "
            "refusing to mark that many removed in one go")
    con.execute("""
        UPDATE raw.complaints SET removed_at = ?, last_updated_at = ?
        WHERE date_received = ? AND removed_at IS NULL
          AND complaint_id NOT IN (SELECT complaint_id FROM present)
    """, [ts, ts, day])
    return int(candidates)


class RemovalGuardError(RuntimeError):
    """A pull would mark an implausibly large share of a day as removed."""


def high_watermark(con: duckdb.DuckDBPyConnection) -> date | None:
    """Latest day fully loaded by a successful run."""
    row = con.execute("""
        SELECT max(d.day) FROM meta.ingest_day_log d
        JOIN meta.ingest_runs r USING (run_id)
        WHERE r.status = 'success' AND NOT d.truncated
    """).fetchone()
    return row[0] if row else None
