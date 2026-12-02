"""Phase 8 assets: export the dashboard's data, then publish it.

    marts/*, anomaly/flags, ml/* -> dashboard/export -> dashboard/publish

`dashboard/export` runs last in daily_refresh and writes small Parquet files
plus manifest.json to data/dashboard/current. It reads the warehouse with a
read-only connection and never writes to it. An export error fails the step:
it is this repo's own code, so it should be loud, and nothing but publishing
depends on it.

`dashboard/publish` uploads dashboard.zip and manifest.json as assets of the
GitHub Release `dashboard-data` (`gh release upload --clobber`), where the
app downloads them. Nothing goes into git history and the app needs no
secrets. Publishing depends on the network and on gh being logged in, so it
retries, then gives up quietly: the step always succeeds, and its check
`dashboard_published` warns instead of failing the run.

(No `from __future__ import annotations`: Dagster reads these type hints at runtime.)
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import duckdb
from dagster import (
    AssetCheckResult,
    AssetCheckSeverity,
    AssetCheckSpec,
    AssetExecutionContext,
    ConfigurableResource,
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


RELEASE_TAG = "dashboard-data"
# The daemon's LaunchAgent has a minimal PATH, so look in the usual places too.
GH_CANDIDATES = ("/opt/homebrew/bin/gh", "/usr/local/bin/gh")


class PublishError(RuntimeError):
    pass


class ReleasePublisher(ConfigurableResource):
    """Uploads files to a GitHub Release with the gh CLI. Tests swap in a fake."""

    tag: str = RELEASE_TAG
    repo: str | None = None          # owner/name; default: this checkout's remote
    gh_bin: str | None = None        # default: $GH_BIN, PATH, then GH_CANDIDATES
    timeout_s: float = 300.0

    def _gh(self) -> str:
        for c in (self.gh_bin, os.getenv("GH_BIN"), shutil.which("gh"), *GH_CANDIDATES):
            if c and Path(c).exists():
                return c
        raise PublishError("gh CLI not found (set GH_BIN)")

    def _run(self, *args: str) -> str:
        cmd = [self._gh(), *args] + (["--repo", self.repo] if self.repo else [])
        try:
            p = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                               timeout=self.timeout_s)
        except subprocess.TimeoutExpired as e:
            raise PublishError(f"gh {args[0]} {args[1]} timed out") from e
        if p.returncode != 0:
            raise PublishError(f"gh {' '.join(args[:2])} failed: {(p.stderr or p.stdout).strip()[:500]}")
        return p.stdout

    def ensure_release(self) -> None:
        try:
            self._run("release", "view", self.tag, "--json", "tagName")
        except PublishError:
            self._run("release", "create", self.tag, "--title", "Dashboard data",
                      "--notes", "Daily export for the public dashboard, replaced by every "
                                 "daily_refresh run. Not a software release.",
                      "--prerelease", "--latest=false")

    def upload(self, files: list[Path]) -> dict[str, int]:
        """Upload (replacing) the files; returns the published size of each asset."""
        self.ensure_release()
        self._run("release", "upload", self.tag, *map(str, files), "--clobber")
        assets = json.loads(self._run("release", "view", self.tag, "--json", "assets"))["assets"]
        return {a["name"]: a["size"] for a in assets}


class PublishConfig(Config):
    out_dir: str | None = None
    # Waits before each retry; 4 tries in all.
    retry_delays_s: list[float] = [30.0, 60.0, 120.0]


@asset(key=["dashboard", "publish"], group_name=GROUP, deps=[dashboard_export], kinds={"github"},
       check_specs=[AssetCheckSpec(
           "dashboard_published", asset=AssetKey(["dashboard", "publish"]), blocking=False,
           description="The new bundle reached the GitHub Release. Warns only; the app keeps "
                       "serving the previous one.")],
       description="Upload the dashboard bundle to the GitHub Release the app reads. Never fails the run.")
def dashboard_publish(context: AssetExecutionContext, config: PublishConfig,
                      dashboard_publisher: ReleasePublisher) -> MaterializeResult:
    current = (Path(config.out_dir) if config.out_dir else export_dir()) / "current"
    files = [current / ex.BUNDLE_NAME, current / ex.MANIFEST_NAME]
    attempts, error, published = 0, None, {}
    for delay in [0.0, *config.retry_delays_s]:
        if delay:
            context.log.warning(f"publish failed ({error}); retrying in {delay:.0f}s")
            time.sleep(delay)
        attempts += 1
        try:
            missing = [f.name for f in files if not f.exists()]
            if missing:
                raise PublishError(f"nothing to publish: {missing} not in {current}")
            published = dashboard_publisher.upload(files)
            want = {f.name: f.stat().st_size for f in files}
            wrong = {n: (published.get(n), size) for n, size in want.items() if published.get(n) != size}
            if wrong:
                raise PublishError(f"release assets don't match the local files (published, local): {wrong}")
            error = None
            break
        except Exception as e:   # noqa: BLE001 - publishing must never fail the run
            error = f"{type(e).__name__}: {e}"
    ok = error is None
    if not ok:
        context.log.warning(f"publish gave up after {attempts} tries: {error}")
    as_of = None
    if (current / ex.MANIFEST_NAME).exists():
        as_of = json.loads((current / ex.MANIFEST_NAME).read_text()).get("as_of")
    meta = {"published": ok, "attempts": attempts, "as_of": as_of,
            "error": error or "", "release": dashboard_publisher.tag}
    return MaterializeResult(
        metadata=meta,
        check_results=[AssetCheckResult(
            check_name="dashboard_published", passed=ok, severity=AssetCheckSeverity.WARN,
            metadata={"attempts": attempts, "error": error or ""})],
    )
