"""Phase 8: export pre-aggregated tables for the public dashboard.

The dashboard never opens the warehouse. This module reads it once a day and
writes a bundle of small Parquet files plus manifest.json, then zips them so
the app downloads one consistent file.

Privacy rules, enforced by FORBIDDEN_COLUMNS and the tests:
- no ZIP codes or raw JSON anywhere;
- no per-complaint rows, except `narratives_test`: the classifier's test
  narratives, with the fields CFPB itself publishes for each narrative
  (complaint_id, date, company, state). Narratives the classifier's PII flag
  caught are left out.

Every table has a declared schema (SCHEMAS). Queries are wrapped in casts to
that schema, and a table whose source tables don't exist yet (say, a fresh
warehouse with no classifier run) is written empty with the same columns, so
the app can always rely on the shape.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..anomalies import baseline, detect, pipeline, scope

SCHEMA_VERSION = 1
BUNDLE_NAME = "dashboard.zip"
MANIFEST_NAME = "manifest.json"
TOP_COMPANIES = 100
TOP_REMOVAL_COMPANIES = 10
COVERAGE_CUTOFFS = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0)
BASELINE_CLASSIFIER = "tfidf-logreg"
OTHER_COMPANIES = "All other companies"

# Column names that must never leave the warehouse, in any table.
FORBIDDEN_COLUMNS = ("zip_code", "zip", "raw_json")
# complaint_id is allowed only here.
PER_COMPLAINT_TABLES = ("narratives_test",)

SCHEMAS: dict[str, list[tuple[str, str]]] = {
    "daily_volume": [("day", "DATE"), ("product", "VARCHAR"), ("complaints", "BIGINT")],
    "monthly_company": [
        ("month", "DATE"), ("company", "VARCHAR"), ("product", "VARCHAR"),
        ("complaints", "BIGINT"), ("timely", "BIGINT"),
        ("closed_with_explanation", "BIGINT"), ("non_monetary_relief", "BIGINT"),
        ("monetary_relief", "BIGINT"), ("in_progress", "BIGINT"), ("untimely_response", "BIGINT"),
        ("avg_days_to_company", "DOUBLE"),
    ],
    "monthly_state": [
        ("month", "DATE"), ("state", "VARCHAR"), ("product", "VARCHAR"),
        ("complaints", "BIGINT"), ("timely", "BIGINT"), ("monetary_relief", "BIGINT"),
    ],
    "pipeline_runs": [
        ("run_id", "VARCHAR"), ("job", "VARCHAR"), ("status", "VARCHAR"),
        ("started_at", "TIMESTAMP"), ("ended_at", "TIMESTAMP"), ("duration_s", "DOUBLE"),
    ],
    "ingest_runs": [
        ("ingest_run_id", "VARCHAR"), ("started_at", "TIMESTAMP"), ("finished_at", "TIMESTAMP"),
        ("status", "VARCHAR"), ("window_start", "DATE"), ("window_end", "DATE"),
        ("fetched", "BIGINT"), ("inserted", "BIGINT"), ("updated", "BIGINT"),
        ("removed", "BIGINT"), ("error", "VARCHAR"),
    ],
    "ingest_days": [
        ("ingest_run_id", "VARCHAR"), ("day", "DATE"), ("fetched", "BIGINT"),
        ("reported_total", "BIGINT"), ("inserted", "BIGINT"), ("updated", "BIGINT"),
        ("removed", "BIGINT"), ("truncated", "BOOLEAN"), ("loaded_at", "TIMESTAMP"),
    ],
    "removals": [
        ("removed_on", "DATE"), ("date_received", "DATE"), ("company", "VARCHAR"),
        ("removed", "BIGINT"),
    ],
    "check_results": [
        ("run_id", "VARCHAR"), ("evaluated_at", "TIMESTAMP"), ("asset", "VARCHAR"),
        ("check_name", "VARCHAR"), ("passed", "BOOLEAN"), ("severity", "VARCHAR"),
        ("blocking", "BOOLEAN"),
    ],
    "anomaly_flags": [
        ("series_id", "VARCHAR"), ("level", "VARCHAR"), ("company", "VARCHAR"),
        ("product", "VARCHAR"), ("day", "DATE"), ("observed", "INTEGER"),
        ("expected", "DOUBLE"), ("z", "DOUBLE"), ("severity", "VARCHAR"), ("method", "VARCHAR"),
        ("first_flagged_at", "TIMESTAMP"),
    ],
    "anomaly_series": [
        ("series_id", "VARCHAR"), ("level", "VARCHAR"), ("company", "VARCHAR"),
        ("product", "VARCHAR"), ("day", "DATE"), ("observed", "INTEGER"),
        ("expected", "DOUBLE"), ("z", "DOUBLE"),
    ],
    "anomaly_coverage": [
        ("min_mean_per_day", "DOUBLE"), ("series_scored", "INTEGER"),
        ("share_all", "DOUBLE"), ("share_excl_bureaus", "DOUBLE"),
    ],
    "lag_curve": [
        ("age_days", "INTEGER"), ("days_observed", "INTEGER"),
        ("median_completeness", "DOUBLE"), ("p10_completeness", "DOUBLE"),
        ("settle_days", "INTEGER"),
    ],
    "anomaly_eval": [
        ("method", "VARCHAR"), ("threshold", "DOUBLE"), ("target_fpr", "DOUBLE"),
        ("size", "DOUBLE"), ("duration", "INTEGER"), ("bucket", "VARCHAR"),
        ("recall", "DOUBLE"), ("precision", "DOUBLE"), ("fpr", "DOUBLE"),
        ("event_recall", "DOUBLE"), ("injected_days", "INTEGER"), ("events", "INTEGER"),
        ("evaluated_at", "TIMESTAMP"),
    ],
    "classifier_metrics": [
        ("version", "VARCHAR"), ("classifier", "VARCHAR"), ("prompt_version", "VARCHAR"),
        ("level", "VARCHAR"), ("label", "VARCHAR"), ("precision", "DOUBLE"),
        ("recall", "DOUBLE"), ("f1", "DOUBLE"), ("support", "INTEGER"),
        ("accuracy", "DOUBLE"), ("macro_f1", "DOUBLE"),
    ],
    "classifier_runs": [
        ("version", "VARCHAR"), ("classifier", "VARCHAR"), ("prompt_version", "VARCHAR"),
        ("model", "VARCHAR"), ("n", "INTEGER"), ("input_tokens", "BIGINT"),
        ("output_tokens", "BIGINT"), ("cost_usd", "DOUBLE"), ("pii_flagged", "INTEGER"),
    ],
    "classifier_confusion": [
        ("version", "VARCHAR"), ("true_product", "VARCHAR"), ("pred_product", "VARCHAR"),
        ("n", "INTEGER"),
    ],
    "narratives_test": [
        ("complaint_id", "VARCHAR"), ("date_received", "DATE"), ("company", "VARCHAR"),
        ("state", "VARCHAR"), ("product", "VARCHAR"), ("issue", "VARCHAR"),
        ("narrative", "VARCHAR"),
        ("baseline_product", "VARCHAR"), ("baseline_issue", "VARCHAR"),
        ("v1_product", "VARCHAR"), ("v1_issue", "VARCHAR"),
        ("v2_product", "VARCHAR"), ("v2_issue", "VARCHAR"),
    ],
}

_FACT = """
marts.fct_complaints f
JOIN marts.dim_date d    ON d.date_key = f.date_received_key
JOIN marts.dim_product p ON p.product_key = f.product_key
"""

# Classifier versions in the order they were run: the TF-IDF baseline, then
# each Claude prompt as v1, v2, ...
_VERSIONS = f"""
versions AS (
    SELECT classifier, prompt_version, any_value(served_model) AS model,
           CASE WHEN classifier = '{BASELINE_CLASSIFIER}' THEN 'baseline'
                ELSE 'v' || dense_rank() OVER (
                    PARTITION BY classifier = '{BASELINE_CLASSIFIER}' ORDER BY min(predicted_at))
           END AS version
    FROM ml.narrative_predictions GROUP BY classifier, prompt_version
)"""

_PII = """
pii AS (SELECT DISTINCT complaint_id FROM ml.narrative_predictions WHERE len(pii_types) > 0)"""

_RESPONSE = {
    "closed_with_explanation": "Closed with explanation",
    "non_monetary_relief": "Closed with non-monetary relief",
    "monetary_relief": "Closed with monetary relief",
    "in_progress": "In progress",
    "untimely_response": "Untimely response",
}

SQL: dict[str, tuple[tuple[str, ...], str]] = {
    # table -> (source tables it needs, query)
    "daily_volume": (("marts.fct_complaints", "marts.dim_date", "marts.dim_product"), f"""
        SELECT d.date_day AS day, p.product, count(*) AS complaints
        FROM {_FACT} GROUP BY ALL ORDER BY day, product"""),

    "monthly_company": (("marts.fct_complaints", "marts.dim_date", "marts.dim_product",
                         "marts.dim_company"), f"""
        WITH top AS (
            SELECT company_key FROM marts.fct_complaints
            GROUP BY 1 ORDER BY count(*) DESC LIMIT {TOP_COMPANIES})
        SELECT date_trunc('month', d.date_day)::DATE AS month,
               CASE WHEN top.company_key IS NULL THEN '{OTHER_COMPANIES}' ELSE c.company_name END AS company,
               p.product, count(*) AS complaints, count(*) FILTER (WHERE f.is_timely) AS timely,
               {", ".join(f"count(*) FILTER (WHERE f.company_response = '{v}') AS {k}"
                          for k, v in _RESPONSE.items())},
               avg(f.days_to_company) AS avg_days_to_company
        FROM {_FACT}
        JOIN marts.dim_company c ON c.company_key = f.company_key
        LEFT JOIN top ON top.company_key = f.company_key
        GROUP BY ALL ORDER BY month, complaints DESC"""),

    "monthly_state": (("marts.fct_complaints", "marts.dim_date", "marts.dim_product"), f"""
        SELECT date_trunc('month', d.date_day)::DATE AS month, f.state_code AS state, p.product,
               count(*) AS complaints, count(*) FILTER (WHERE f.is_timely) AS timely,
               count(*) FILTER (WHERE f.has_monetary_relief) AS monetary_relief
        FROM {_FACT} GROUP BY ALL ORDER BY month, state, product"""),

    # A run still marked 'running' a day after it started was killed; nothing
    # will ever finish it.
    "ingest_runs": (("meta.ingest_runs", "meta.ingest_day_log"), """
        SELECT r.run_id AS ingest_run_id, r.started_at, r.finished_at,
               CASE WHEN r.status = 'running' AND r.finished_at IS NULL
                         AND r.started_at < now()::TIMESTAMP - INTERVAL 1 DAY
                    THEN 'abandoned' ELSE r.status END AS status,
               r.window_start, r.window_end, r.fetched, r.inserted, r.updated,
               coalesce(l.removed, 0) AS removed,
               left(split_part(r.error, chr(10), 1), 200) AS error
        FROM meta.ingest_runs r
        LEFT JOIN (SELECT run_id, sum(removed) AS removed FROM meta.ingest_day_log GROUP BY 1) l
               ON l.run_id = r.run_id
        ORDER BY r.started_at"""),

    "ingest_days": (("meta.ingest_day_log",), """
        SELECT run_id AS ingest_run_id, day, fetched, reported_total, inserted, updated,
               coalesce(removed, 0) AS removed, truncated, loaded_at
        FROM meta.ingest_day_log ORDER BY loaded_at, day"""),

    "removals": (("raw.complaints",), f"""
        WITH r AS (
            SELECT removed_at::DATE AS removed_on, date_received,
                   raw_json->>'company' AS company
            FROM raw.complaints WHERE removed_at IS NOT NULL),
        top AS (SELECT company FROM r GROUP BY 1 ORDER BY count(*) DESC LIMIT {TOP_REMOVAL_COMPANIES})
        SELECT removed_on, date_received,
               CASE WHEN top.company IS NULL THEN 'Other' ELSE r.company END AS company,
               count(*) AS removed
        FROM r LEFT JOIN top USING (company)
        GROUP BY ALL ORDER BY removed_on, date_received"""),

    "anomaly_flags": (("anomaly.flags",), """
        SELECT series_id, level, company, product, day, observed, expected, z, severity, method,
               first_flagged_at
        FROM anomaly.flags ORDER BY day, series_id"""),

    "lag_curve": (("anomaly.lag_curve",), """
        SELECT age_days, days_observed, median_completeness, p10_completeness, settle_days
        FROM anomaly.lag_curve ORDER BY age_days"""),

    "anomaly_eval": (("anomaly.eval",), """
        SELECT * FROM anomaly.eval ORDER BY target_fpr, method, size, duration, bucket"""),

    "classifier_metrics": (("ml.narrative_eval", "ml.narrative_predictions"), f"""
        WITH {_VERSIONS}
        SELECT v.version, e.classifier, e.prompt_version, e.level, e.label, e.precision,
               e.recall, e.f1, e.support, e.accuracy, e.macro_f1
        FROM ml.narrative_eval e JOIN versions v USING (classifier, prompt_version)
        ORDER BY v.version, e.level, e.label"""),

    "classifier_runs": (("ml.narrative_predictions", "ml.narrative_split"), f"""
        WITH {_VERSIONS}
        SELECT v.version, p.classifier, p.prompt_version, any_value(v.model) AS model,
               count(*) AS n, sum(p.input_tokens) AS input_tokens,
               sum(p.output_tokens) AS output_tokens, sum(coalesce(p.cost_usd, 0)) AS cost_usd,
               count(*) FILTER (WHERE len(p.pii_types) > 0) AS pii_flagged
        FROM ml.narrative_predictions p
        JOIN ml.narrative_split s ON s.complaint_id = p.complaint_id AND s.split = 'test'
        JOIN versions v USING (classifier, prompt_version)
        GROUP BY ALL ORDER BY v.version"""),

    "classifier_confusion": (("ml.narrative_confusion", "ml.narrative_predictions"), f"""
        WITH {_VERSIONS}
        SELECT v.version, c.true_product, c.pred_product, c.n
        FROM ml.narrative_confusion c JOIN versions v USING (classifier, prompt_version)
        ORDER BY v.version, c.true_product, c.pred_product"""),

    "narratives_test": (("archive.narratives", "ml.narrative_split", "ml.narrative_predictions",
                         "marts.fct_complaints"), f"""
        WITH {_VERSIONS}, {_PII},
        preds AS (
            SELECT p.complaint_id,
                   {", ".join(f"max(p.pred_{k}) FILTER (WHERE v.version = '{ver}') AS {ver}_{k}"
                              for ver in ("baseline", "v1", "v2") for k in ("product", "issue"))}
            FROM ml.narrative_predictions p JOIN versions v USING (classifier, prompt_version)
            GROUP BY 1)
        SELECT a.complaint_id, a.date_received, a.company, f.state_code AS state,
               a.product, a.issue, a.narrative, preds.* EXCLUDE (complaint_id)
        FROM archive.narratives a
        JOIN ml.narrative_split s ON s.complaint_id = a.complaint_id AND s.split = 'test'
        LEFT JOIN marts.fct_complaints f ON f.complaint_id = a.complaint_id
        LEFT JOIN preds ON preds.complaint_id = a.complaint_id
        WHERE a.complaint_id NOT IN (SELECT complaint_id FROM pii)
        ORDER BY a.date_received, a.complaint_id"""),
}

PYTHON_TABLES = ("pipeline_runs", "check_results", "anomaly_series", "anomaly_coverage")
assert set(SQL) | set(PYTHON_TABLES) == set(SCHEMAS)

# Trimmed copy for the bundled sample snapshot: filters over each written table `t`.
SAMPLE_FILTERS = {
    "daily_volume": "WHERE day > (SELECT max(day) FROM t) - INTERVAL 90 DAY",
    "monthly_company": "WHERE month > (SELECT max(month) FROM t) - INTERVAL 3 MONTH "
                       f"AND company IN (SELECT company FROM t WHERE company <> '{OTHER_COMPANIES}' "
                       "GROUP BY 1 ORDER BY sum(complaints) DESC LIMIT 20)",
    "monthly_state": "WHERE month > (SELECT max(month) FROM t) - INTERVAL 3 MONTH",
    "anomaly_series": "WHERE series_id IN (SELECT series_id FROM t GROUP BY 1 "
                      "ORDER BY max(observed) DESC NULLS LAST LIMIT 12) "
                      "AND day > (SELECT max(day) FROM t) - INTERVAL 120 DAY",
    "narratives_test": "USING SAMPLE 50 ROWS (reservoir, 7)",
}


@dataclass
class ExportResult:
    path: Path                      # the folder now in place (…/current)
    manifest: dict = field(default_factory=dict)


def _exists(con, qualified: str) -> bool:
    schema, table = qualified.split(".")
    return con.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE schema_name = ? AND table_name = ?",
        [schema, table]).fetchall()[0][0] > 0 or con.execute(
        "SELECT count(*) FROM duckdb_views() WHERE schema_name = ? AND view_name = ?",
        [schema, table]).fetchall()[0][0] > 0


def _typed(table: str, query: str | None) -> str:
    cols = SCHEMAS[table]
    if query is None:
        return "SELECT " + ", ".join(f'CAST(NULL AS {t}) AS "{c}"' for c, t in cols) + " LIMIT 0"
    return ("SELECT " + ", ".join(f'CAST("{c}" AS {t}) AS "{c}"' for c, t in cols)
            + f" FROM ({query}) q")


def _copy(con, select_sql: str, path: Path) -> None:
    con.execute(f"COPY ({select_sql}) TO '{path}' (FORMAT parquet, COMPRESSION zstd)").fetchall()


def _frame(table: str, rows: list[dict]) -> pd.DataFrame:
    cols = [c for c, _ in SCHEMAS[table]]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame({c: pd.Series(dtype=object) for c in cols})


def anomaly_frames(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(anomaly_series, anomaly_coverage).

    anomaly.flags stores the expected value only on flagged days, so the
    robust_z baseline is recomputed here for every scored series to draw
    observed vs expected on every day. Truncated days have no observation.
    """
    needs = ("anomaly.series_scope", *SQL["monthly_company"][0])
    if not all(_exists(con, t) for t in needs):
        return _frame("anomaly_series", []), _frame("anomaly_coverage", [])
    scored = {r[0] for r in con.execute(
        "SELECT series_id FROM anomaly.series_scope WHERE scored").fetchall()}
    days, series = pipeline.load_series(con)
    trunc = pipeline.truncated_days(con) if _exists(con, "meta.ingest_day_log") else set()

    parts = []
    for s in series:
        if s.series_id not in scored:
            continue
        y = detect.apply_missing(s.counts, days, trunc)
        expected, z = baseline.robust_z(y)
        parts.append(pd.DataFrame({
            "series_id": s.series_id, "level": s.level, "company": s.company,
            "product": s.product, "day": days,
            "observed": pd.array(np.where(np.isnan(y), np.nan, y), dtype="Int64"),
            "expected": expected, "z": z,
        }))
    series_df = pd.concat(parts, ignore_index=True) if parts else _frame("anomaly_series", [])

    coverage = []
    for cutoff in COVERAGE_CUTOFFS:
        decisions = scope.decide_all(series, cutoff)
        cov = scope.coverage(series, decisions)
        coverage.append({
            "min_mean_per_day": cutoff,
            "series_scored": sum(d.scored and d.level == "company_product" for d in decisions),
            "share_all": cov["volume_share_scored"],
            "share_excl_bureaus": cov["volume_share_scored_excl_bureaus"],
        })
    return series_df, _frame("anomaly_coverage", coverage)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_tables(con, out: Path, runs: list[dict], checks: list[dict]) -> dict[str, int]:
    counts = {}
    for table, (needs, query) in SQL.items():
        ok = all(_exists(con, t) for t in needs)
        _copy(con, _typed(table, query if ok else None), out / f"{table}.parquet")

    series_df, coverage_df = anomaly_frames(con)
    frames = {
        "pipeline_runs": _frame("pipeline_runs", runs),
        "check_results": _frame("check_results", checks),
        "anomaly_series": series_df,
        "anomaly_coverage": coverage_df,
    }
    for table, df in frames.items():
        con.register("_frame", df)
        try:
            _copy(con, _typed(table, "SELECT * FROM _frame"), out / f"{table}.parquet")
        finally:
            con.unregister("_frame")

    for table in SCHEMAS:
        counts[table] = con.execute(
            f"SELECT count(*) FROM read_parquet('{out / f'{table}.parquet'}')").fetchall()[0][0]
    return counts


def _sample(con, full: Path, out: Path) -> dict[str, int]:
    counts = {}
    for table in SCHEMAS:
        src = full / f"{table}.parquet"
        where = SAMPLE_FILTERS.get(table, "")
        con.execute(f"CREATE OR REPLACE TEMP VIEW t AS SELECT * FROM read_parquet('{src}')")
        _copy(con, f"SELECT * FROM t {where}", out / f"{table}.parquet")
        counts[table] = con.execute(
            f"SELECT count(*) FROM read_parquet('{out / f'{table}.parquet'}')").fetchall()[0][0]
    con.execute("DROP VIEW t")
    return counts


def _manifest(con, out: Path, counts: dict[str, int], git_sha: str | None, sample: bool,
              now: datetime) -> dict:
    as_of = data_through = None
    if _exists(con, "meta.ingest_runs"):
        as_of = con.execute("SELECT max(finished_at) FROM meta.ingest_runs "
                            "WHERE status = 'success'").fetchall()[0][0]
    if all(_exists(con, t) for t in SQL["daily_volume"][0]):
        data_through = con.execute(f"SELECT max(d.date_day) FROM {_FACT}").fetchall()[0][0]
    settle = pipeline.read_settle_days(con) if _exists(con, "anomaly.lag_curve") else None
    return {
        "schema_version": SCHEMA_VERSION,
        "as_of": as_of.replace(tzinfo=timezone.utc).isoformat() if as_of else None,
        "data_through": data_through.isoformat() if data_through else None,
        "exported_at": now.isoformat(),
        "git_sha": git_sha,
        "sample": sample,
        "settle_days": settle,
        "tables": {
            t: {"rows": counts[t], "bytes": (out / f"{t}.parquet").stat().st_size,
                "sha256": _sha256(out / f"{t}.parquet"),
                "columns": {c: ty for c, ty in SCHEMAS[t]}}
            for t in SCHEMAS
        },
    }


def _swap_into_place(tmp: Path, target: Path) -> None:
    """Replace `target` with `tmp`. The old folder stays whole until the new one is ready."""
    old = target.with_name(f".old-{uuid.uuid4().hex[:8]}")
    if target.exists():
        target.rename(old)
    tmp.rename(target)
    shutil.rmtree(old, ignore_errors=True)


def export(con: duckdb.DuckDBPyConnection, out_dir: str | Path, *, runs: list[dict] | None = None,
           checks: list[dict] | None = None, git_sha: str | None = None, sample: bool = False,
           now: datetime | None = None) -> ExportResult:
    """Write every table, manifest.json and dashboard.zip to <out_dir>/current.

    Built in a temporary sibling folder and renamed into place, so a failed
    export leaves the previous bundle untouched.
    """
    now = now or datetime.now(timezone.utc)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".tmp-{uuid.uuid4().hex[:8]}"
    tmp.mkdir()
    try:
        counts = _write_tables(con, tmp, runs or [], checks or [])
        if sample:
            full, tmp = tmp, out_dir / f".tmp-{uuid.uuid4().hex[:8]}"
            tmp.mkdir()
            counts = _sample(con, full, tmp)
            shutil.rmtree(full)
        manifest = _manifest(con, tmp, counts, git_sha, sample, now)
        (tmp / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
        with zipfile.ZipFile(tmp / BUNDLE_NAME, "w", zipfile.ZIP_STORED) as z:
            # Parquet is already compressed; storing keeps the zip quick to read.
            z.write(tmp / MANIFEST_NAME, MANIFEST_NAME)
            for t in SCHEMAS:
                z.write(tmp / f"{t}.parquet", f"{t}.parquet")
        target = out_dir / "current"
        _swap_into_place(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return ExportResult(path=target, manifest=manifest)


def main(argv: list[str] | None = None) -> None:
    """Export by hand. `--snapshot` refreshes the sample bundled with the app:

        python -m cfpb_platform.dashboard.export --snapshot
    """
    import argparse
    import os

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--db", default=os.getenv("CFPB_DB_PATH", "data/warehouse.duckdb"))
    p.add_argument("--out", default="data/dashboard")
    p.add_argument("--sample", action="store_true", help="trimmed export, like the snapshot")
    p.add_argument("--snapshot", action="store_true",
                   help="sample export copied to dashboard/snapshot/dashboard.zip")
    a = p.parse_args(argv)
    runs = checks = None
    try:   # run and check history live in the Dagster instance, when there is one
        from dagster import DagsterInstance

        from ..orchestration.dashboard_assets import check_history, git_sha, run_history
        inst = DagsterInstance.get()
        runs, checks, sha = run_history(inst), check_history(inst), git_sha()
    except Exception as e:  # noqa: BLE001
        print(f"no Dagster history ({type(e).__name__}); those tables will be empty")
        sha = None
    con = duckdb.connect(a.db, read_only=True)
    out = Path(a.out) / ("snapshot" if a.snapshot else "")
    res = export(con, out, runs=runs, checks=checks, git_sha=sha, sample=a.sample or a.snapshot)
    if a.snapshot:
        dest = Path(__file__).resolve().parents[3] / "dashboard" / "snapshot" / BUNDLE_NAME
        shutil.copy(res.path / BUNDLE_NAME, dest)
        print(f"wrote {dest}")
    for t, v in res.manifest["tables"].items():
        print(f"{t:22} {v['rows']:>8,}")


if __name__ == "__main__":
    main()
