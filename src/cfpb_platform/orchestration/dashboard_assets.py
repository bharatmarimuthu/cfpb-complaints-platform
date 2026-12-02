"""Phase 8 assets: export the dashboard's data, then publish it.

    marts/*, anomaly/flags, ml/* -> dashboard/export -> dashboard/publish

`dashboard/export` runs last in daily_refresh and writes small Parquet files
plus manifest.json to data/dashboard/current. It reads the warehouse with a
read-only connection and never writes to it. An export error fails the step:
it is this repo's own code, so it should be loud, and nothing but publishing
depends on it.

(No `from __future__ import annotations`: Dagster reads these type hints at runtime.)
"""
import os
import subprocess
from pathlib import Path

import duckdb
from dagster import (
    AssetExecutionContext,
    AssetKey,
    Config,
    DagsterEventType,
    DagsterInstance,
    EventRecordsFilter,
    MaterializeResult,
    MetadataValue,
    RunsFilter,
    asset,
)

from ..dashboard import export as ex
from .resources import REPO_ROOT, DuckDBWarehouse

GROUP = "dashboard"
DAILY_JOB = "daily_refresh"
DEFAULT_EXPORT_DIR = REPO_ROOT / "data" / "dashboard"
EXPORT_DEPS = [
    AssetKey(["marts", m]) for m in ("fct_complaints", "dim_company", "dim_product", "dim_date")
] + [AssetKey(["anomaly", "flags"]), AssetKey(["ml", "narrative_eval"])]


def export_dir() -> Path:
    return Path(os.getenv("DASHBOARD_EXPORT_DIR") or DEFAULT_EXPORT_DIR)


class ExportConfig(Config):
    out_dir: str | None = None   # default: $DASHBOARD_EXPORT_DIR or data/dashboard


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def run_history(instance: DagsterInstance, limit: int = 365) -> list[dict]:
    """daily_refresh runs from the Dagster instance, newest first. The run doing
    the export is still going, so it has no end time yet."""
    rows = []
    for r in instance.get_run_records(RunsFilter(job_name=DAILY_JOB), limit=limit):
        start, end = r.start_time, r.end_time
        rows.append({
            "run_id": r.dagster_run.run_id, "job": r.dagster_run.job_name,
            "status": r.dagster_run.status.value,
            "started_at": _ts(start), "ended_at": _ts(end),
            "duration_s": (end - start) if start and end else None,
        })
    return rows


def check_history(instance: DagsterInstance, limit: int = 50_000) -> list[dict]:
    """Every asset check result Dagster recorded: the raw-load gates, the dbt
    tests and the anomaly WARN check."""
    rows = []
    for rec in instance.get_event_records(
            EventRecordsFilter(DagsterEventType.ASSET_CHECK_EVALUATION), limit=limit):
        entry = rec.event_log_entry
        ev = entry.dagster_event.event_specific_data
        rows.append({
            "run_id": entry.run_id, "evaluated_at": _ts(entry.timestamp),
            "asset": ev.asset_key.to_user_string(), "check_name": ev.check_name,
            "passed": ev.passed, "severity": ev.severity.value,
            "blocking": bool(getattr(ev, "blocking", False)),
        })
    return rows


def _ts(epoch: float | None):
    import datetime as dt
    return dt.datetime.fromtimestamp(epoch, dt.timezone.utc).replace(tzinfo=None) if epoch else None


@asset(key=["dashboard", "export"], group_name=GROUP, deps=EXPORT_DEPS, kinds={"python", "parquet"},
       description="Pre-aggregated Parquet tables + manifest.json for the public dashboard.")
def dashboard_export(context: AssetExecutionContext, config: ExportConfig,
                     warehouse: DuckDBWarehouse) -> MaterializeResult:
    out = Path(config.out_dir) if config.out_dir else export_dir()
    runs = run_history(context.instance)
    checks = check_history(context.instance)
    con = duckdb.connect(warehouse.db_path, read_only=True)
    try:
        res = ex.export(con, out, runs=runs, checks=checks, git_sha=git_sha())
    finally:
        con.close()
    m = res.manifest
    table = ["| table | rows | KB |", "|---|---|---|"] + [
        f"| {t} | {v['rows']:,} | {v['bytes'] / 1024:.1f} |" for t, v in m["tables"].items()]
    return MaterializeResult(metadata={
        "path": str(res.path), "as_of": m["as_of"], "data_through": m["data_through"],
        "schema_version": m["schema_version"],
        "bundle_kb": round((res.path / ex.BUNDLE_NAME).stat().st_size / 1024, 1),
        "tables": MetadataValue.md("\n".join(table)),
    })
