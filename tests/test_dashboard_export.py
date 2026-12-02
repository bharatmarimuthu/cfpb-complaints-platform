"""Phase 8: the dashboard export. Schema, row counts, manifest, privacy rules,
the atomic swap, and the Dagster wiring. All offline."""
from __future__ import annotations

import hashlib
from pathlib import Path
import json
import zipfile
from datetime import datetime

import dagster as dg
import duckdb
import pytest
from dagster_dbt import DbtCliResource

from cfpb_platform.dashboard import export as ex
from cfpb_platform.narratives import archive as arch
from cfpb_platform.narratives import store as nstore
from cfpb_platform.orchestration.anomaly_assets import (
    anomaly_flags,
    anomaly_lag_curve,
    anomaly_series_scope,
)
from cfpb_platform.orchestration.assets import cfpb_dbt_assets, raw_complaints
from cfpb_platform.orchestration.checks import raw_complaints_checks
from cfpb_platform.orchestration.dashboard_assets import dashboard_export, dashboard_publish
from cfpb_platform.orchestration.resources import (
    DBT_PROJECT_DIR,
    DuckDBWarehouse,
    KeepAwake,
    dbt_executable,
)

from test_dashboard_publish import FakePublisher
from test_orchestration import FakeCFPBApi

EXPORT = dg.AssetKey(["dashboard", "export"])


def parquet_columns(path) -> list[tuple[str, str]]:
    rows = duckdb.connect().execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()
    return [(r[0], r[1]) for r in rows]


def assert_bundle_matches_schema(current):
    manifest = json.loads((current / ex.MANIFEST_NAME).read_text())
    assert manifest["schema_version"] == ex.SCHEMA_VERSION
    assert set(manifest["tables"]) == set(ex.SCHEMAS)
    con = duckdb.connect()
    for table, cols in ex.SCHEMAS.items():
        path = current / f"{table}.parquet"
        assert parquet_columns(path) == cols, table
        info = manifest["tables"][table]
        assert info["rows"] == con.execute(f"SELECT count(*) FROM '{path}'").fetchone()[0]
        assert info["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with zipfile.ZipFile(current / ex.BUNDLE_NAME) as z:
        assert set(z.namelist()) == {ex.MANIFEST_NAME, *(f"{t}.parquet" for t in ex.SCHEMAS)}
        assert json.loads(z.read(ex.MANIFEST_NAME)) == manifest
    return manifest


# ---------- privacy and schema rules, independent of data ----------

def test_no_forbidden_columns_and_complaint_ids_only_in_narratives():
    for table, cols in ex.SCHEMAS.items():
        names = {c for c, _ in cols}
        assert not names & set(ex.FORBIDDEN_COLUMNS), table
        if table not in ex.PER_COMPLAINT_TABLES:
            assert "complaint_id" not in names, table
    assert {"complaint_id", "date_received", "company", "state"} <= {
        c for c, _ in ex.SCHEMAS["narratives_test"]}


def test_empty_warehouse_gives_every_table_empty_with_its_schema(tmp_path):
    res = ex.export(duckdb.connect(), tmp_path)
    manifest = assert_bundle_matches_schema(res.path)
    assert all(t["rows"] == 0 for t in manifest["tables"].values())
    assert manifest["as_of"] is None and manifest["data_through"] is None


# ---------- narratives: versions, PII exclusion, CFPB fields ----------

@pytest.fixture
def ml_warehouse():
    con = duckdb.connect()
    arch.ensure_schema(con)
    nstore.ensure_schema(con)
    con.execute("CREATE SCHEMA marts")
    con.execute("CREATE TABLE marts.fct_complaints (complaint_id VARCHAR, state_code VARCHAR)")
    for i in range(1, 6):
        cid = str(i)
        con.execute("INSERT INTO archive.narratives VALUES (?, '2026-07-01', 'Debt collection', "
                    "NULL, 'Attempts to collect debt not owed', NULL, 'ACME', 'text', 'f.zip')", [cid])
        con.execute("INSERT INTO ml.narrative_split VALUES (?, ?)", [cid, "train" if i == 5 else "test"])
        con.execute("INSERT INTO marts.fct_complaints VALUES (?, ?)", [cid, "UNK" if i == 2 else "CA"])
    pred = ("INSERT INTO ml.narrative_predictions (complaint_id, classifier, prompt_version, "
            "pred_product, pred_issue, pii_types, served_model, cost_usd, input_tokens, "
            "output_tokens, predicted_at) VALUES (?, ?, ?, ?, 'x', ?, ?, ?, 100, 10, ?)")
    for i in range(1, 6):
        cid = str(i)
        con.execute(pred, [cid, "tfidf-logreg", "b1", "Debt collection", [], None, 0.0,
                           datetime(2026, 11, 1)])
        con.execute(pred, [cid, "claude", "pA", "Credit card", [], "m", 0.01, datetime(2026, 11, 2)])
        # Narrative 3 tripped the PII flag in v2 only; it must still be dropped.
        con.execute(pred, [cid, "claude", "pB", "Debt collection", ["ssn"] if i == 3 else [], "m",
                           0.01, datetime(2026, 11, 3)])
    return con


def test_narratives_drop_pii_keep_cfpb_fields_and_name_versions(ml_warehouse, tmp_path):
    res = ex.export(ml_warehouse, tmp_path)
    assert_bundle_matches_schema(res.path)
    rows = duckdb.connect().execute(
        f"SELECT complaint_id, state, company, baseline_product, v1_product, v2_product "
        f"FROM '{res.path}/narratives_test.parquet' ORDER BY 1").fetchall()
    assert rows == [
        ("1", "CA", "ACME", "Debt collection", "Credit card", "Debt collection"),
        ("2", "UNK", "ACME", "Debt collection", "Credit card", "Debt collection"),
        ("4", "CA", "ACME", "Debt collection", "Credit card", "Debt collection"),
    ]   # 3 (PII) and 5 (train) are gone
    runs = duckdb.connect().execute(
        f"SELECT version, n, pii_flagged FROM '{res.path}/classifier_runs.parquet' ORDER BY 1").fetchall()
    assert runs == [("baseline", 4, 0), ("v1", 4, 0), ("v2", 4, 1)]   # test split only


# ---------- atomic swap and sample ----------

def test_failed_export_leaves_the_previous_bundle(ml_warehouse, tmp_path, monkeypatch):
    first = ex.export(ml_warehouse, tmp_path)
    before = (first.path / ex.MANIFEST_NAME).read_text()

    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(ex, "_manifest", boom)
    with pytest.raises(RuntimeError):
        ex.export(ml_warehouse, tmp_path)
    assert (first.path / ex.MANIFEST_NAME).read_text() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["current"]   # no temp folders left


def test_sample_is_trimmed_and_labelled(ml_warehouse, tmp_path):
    res = ex.export(ml_warehouse, tmp_path, sample=True)
    manifest = assert_bundle_matches_schema(res.path)
    assert manifest["sample"] is True
    assert manifest["tables"]["narratives_test"]["rows"] <= 50


# ---------- Dagster: last step of daily_refresh, end to end ----------

def test_export_is_in_daily_refresh_after_detection():
    from cfpb_platform.orchestration.definitions import defs

    assert EXPORT in defs.resolve_job_def("daily_refresh").asset_layer.selected_asset_keys
    graph = defs.resolve_asset_graph()
    assert dg.AssetKey(["anomaly", "flags"]) in graph.get(EXPORT).parent_keys


def test_daily_refresh_writes_and_publishes_the_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("_FAKE_CALLS", "0")
    path = str(tmp_path / "warehouse.duckdb")
    monkeypatch.setenv("CFPB_DB_PATH", path)
    out = tmp_path / "dashboard"
    with dg.instance_for_test() as instance:
        result = dg.materialize(
            [raw_complaints, raw_complaints_checks, cfpb_dbt_assets, anomaly_lag_curve,
             anomaly_series_scope, anomaly_flags, dashboard_export, dashboard_publish],
            resources={
                "warehouse": DuckDBWarehouse(db_path=path),
                "cfpb_api": FakeCFPBApi(),
                "keep_awake": KeepAwake(enabled=False),
                "dbt": DbtCliResource(project_dir=str(DBT_PROJECT_DIR),
                                      dbt_executable=dbt_executable()),
                "dashboard_publisher": FakePublisher(),
            },
            run_config={"ops": {
                "dashboard__export": {"config": {"out_dir": str(out)}},
                "dashboard__publish": {"config": {"out_dir": str(out)}},
            }},
            instance=instance,
        )
    assert result.success
    [published] = [c for c in result.get_asset_check_evaluations()
                   if c.check_name == "dashboard_published"]
    assert published.passed
    manifest = assert_bundle_matches_schema(out / "current")
    con = duckdb.connect(path, read_only=True)
    n = con.execute("SELECT count(*) FROM marts.fct_complaints").fetchone()[0]
    assert manifest["tables"]["daily_volume"]["rows"] > 0
    total = duckdb.connect().execute(
        f"SELECT sum(complaints) FROM '{out}/current/daily_volume.parquet'").fetchone()[0]
    assert total == n == 400
    assert manifest["as_of"] and manifest["data_through"]
    assert manifest["tables"]["check_results"]["rows"] > 0    # read from the Dagster instance


# ---------- known values, against the real warehouse (local only) ----------

REAL_DB = Path(__file__).resolve().parents[1] / "data" / "warehouse.duckdb"


@pytest.mark.skipif(not REAL_DB.exists(), reason="needs the real warehouse (not in CI)")
def test_export_matches_known_warehouse_values(tmp_path):
    try:
        con = duckdb.connect(str(REAL_DB), read_only=True)
    except duckdb.IOException as e:
        pytest.skip(f"warehouse busy: {e}")
    try:
        cur = ex.export(con, tmp_path).path
    finally:
        con.close()
    q = duckdb.connect()

    def one(sql):
        return q.execute(sql.replace("P/", f"{cur}/")).fetchall()

    assert one("SELECT count(*), count(*) FILTER (WHERE severity = 'high') "
               "FROM 'P/anomaly_flags.parquet'") == [(185, 38)]
    assert one("SELECT sum(complaints) FROM 'P/daily_volume.parquet' "
               "WHERE day = '2025-11-15'") == [(11362,)]
    assert one("SELECT observed FROM 'P/anomaly_series.parquet' WHERE day = '2026-10-06' "
               "AND series_id = 'company_product|Experian Information Solutions Inc.|"
               "Credit reporting or other personal consumer reports'") == [(8432,)]
    [(acc,)] = one("SELECT accuracy FROM 'P/classifier_metrics.parquet' "
                   "WHERE version = 'v2' AND level = 'product' AND label = '__overall__'")
    assert round(acc, 3) == 0.834
    assert one("SELECT count(*) FROM 'P/narratives_test.parquet'") == [(996,)]
