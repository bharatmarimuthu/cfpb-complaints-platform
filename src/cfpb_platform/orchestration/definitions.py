"""Dagster entry point. `dagster dev` (run from the repo root) loads `defs` from here.

One job, `daily_refresh`, materializes everything: ingestion first, then the
blocking quality checks on the raw load, then the dbt seed and models in
dependency order, then the Phase 7 spike detection, then the Phase 8
dashboard export and publish. A schedule runs it every
morning. `narrative_eval` and `anomaly_eval` are manual-only jobs.
"""
from __future__ import annotations

import os

from dagster import (
    AssetSelection,
    DefaultScheduleStatus,
    Definitions,
    ScheduleDefinition,
    define_asset_job,
)
from dagster_dbt import DbtCliResource

from .anomaly_assets import (
    EVAL_GROUP as ANOMALY_EVAL_GROUP,
    anomaly_eval,
    anomaly_flags,
    anomaly_lag_curve,
    anomaly_series_scope,
)
from .dashboard_assets import ReleasePublisher, dashboard_export, dashboard_publish
from .assets import cfpb_dbt_assets, dbt_project, raw_complaints
from .checks import raw_complaints_checks
from .narrative_assets import (
    GROUP as NARRATIVES_GROUP,
    NarrativeLLM,
    archive_narratives,
    narrative_baseline_predictions,
    narrative_eval,
    narrative_llm_predictions,
    narrative_split,
)
from .resources import CFPBApi, DuckDBWarehouse, KeepAwake, dbt_executable, resolve_db_path

DB_PATH = resolve_db_path()
# dbt runs as a subprocess and reads the warehouse path from this env var
# (see transform/profiles.yml). An absolute path keeps it pointed at the same
# file the ingestion asset writes.
os.environ["CFPB_DB_PATH"] = DB_PATH

daily_refresh = define_asset_job(
    name="daily_refresh",
    # The narratives assets work on a fixed archive and the LLM step costs
    # money, so they're left out of the daily run. So is the anomaly
    # evaluation, which refits STL tens of thousands of times. Anomaly
    # detection itself (lag curve, scope, flags) runs daily after the marts.
    selection=AssetSelection.all() - AssetSelection.groups(NARRATIVES_GROUP, ANOMALY_EVAL_GROUP),
    description="Pull new and updated complaints, rebuild and test the dbt models, then flag volume spikes.",
)

anomaly_eval_job = define_asset_job(
    name="anomaly_eval",
    selection=AssetSelection.groups(ANOMALY_EVAL_GROUP),
    description="Score both spike detectors on synthetic spikes injected into history. Manual only.",
)

narrative_eval_job = define_asset_job(
    name="narrative_eval",
    selection=AssetSelection.groups(NARRATIVES_GROUP),
    description="Load the narratives archive, classify the test split (baseline + Claude), and score both. Manual only.",
)

daily_refresh_schedule = ScheduleDefinition(
    job=daily_refresh,
    cron_schedule="0 6 * * *",          # 06:00 every day
    execution_timezone="America/New_York",
    # Off by default so `dagster dev` doesn't hit the API until you turn it on.
    default_status=DefaultScheduleStatus.STOPPED,
)

defs = Definitions(
    assets=[raw_complaints, cfpb_dbt_assets, archive_narratives, narrative_split,
            narrative_baseline_predictions, narrative_llm_predictions, narrative_eval,
            anomaly_lag_curve, anomaly_series_scope, anomaly_flags, anomaly_eval,
            dashboard_export, dashboard_publish],
    asset_checks=[raw_complaints_checks],
    jobs=[daily_refresh, narrative_eval_job, anomaly_eval_job],
    schedules=[daily_refresh_schedule],
    resources={
        "warehouse": DuckDBWarehouse(db_path=DB_PATH),
        "cfpb_api": CFPBApi(),
        "keep_awake": KeepAwake(),
        "dashboard_publisher": ReleasePublisher(),
        "narrative_llm": NarrativeLLM(),
        "dbt": DbtCliResource(project_dir=dbt_project, dbt_executable=dbt_executable()),
    },
)
