"""Offline tests for Phase 7 anomaly detection: no network, no warehouse file."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from cfpb_platform.anomalies import baseline, detect, lag, scope, synthetic
from cfpb_platform.anomalies.series import Series, build_series, calendar

WEEKLY = np.array([100, 110, 105, 100, 95, 40, 30], dtype=float)  # Mon..Sun shape


def seasonal_series(weeks: int = 20, rng=None, scale: float = 1.0) -> np.ndarray:
    base = np.tile(WEEKLY * scale, weeks)
    if rng is None:
        return base
    return rng.poisson(base).astype(float)


# ---------- series ----------

def test_build_series_adds_rollups_on_a_zero_filled_calendar():
    days = calendar(date(2026, 1, 1), date(2026, 1, 3))
    rows = [(date(2026, 1, 1), "A", "Card", 2), (date(2026, 1, 3), "B", "Card", 5),
            (date(2026, 1, 2), "A", "Mortgage", 1)]
    by_id = {s.series_id: s for s in build_series(days, rows)}
    assert by_id["company_product|A|Card"].counts.tolist() == [2, 0, 0]
    assert by_id["product|Card"].counts.tolist() == [2, 0, 5]
    assert by_id["total"].counts.tolist() == [2, 1, 5]
    assert len(by_id) == 3 + 2 + 1


# ---------- baselines ----------

def test_robust_z_expects_the_same_weekday_median_and_flags_a_spike():
    y = seasonal_series()
    t = 7 * 15  # a Monday with 15 weeks of history
    y[t] = 300
    expected, z = baseline.robust_z(y)
    assert expected[t] == 100
    # MAD is 0 on a perfectly regular series, so the Poisson floor sets the scale.
    assert z[t] == pytest.approx((300 - 100) / 10)
    assert np.isnan(z[: 7 * 6]).all()  # fewer than 6 same-weekday points: not scored


def test_robust_z_floor_keeps_quiet_series_finite():
    y = np.zeros(70)
    y[-1] = 2
    _, z = baseline.robust_z(y)
    assert z[-1] == pytest.approx(2.0)  # (2 - 0) / sqrt(max(0, 1))


@pytest.mark.parametrize("method", baseline.METHODS)
def test_scores_never_look_ahead(method):
    y = seasonal_series(rng=np.random.default_rng(1))
    _, z1 = baseline.score(y, method)
    y2 = y.copy()
    y2[100:] *= 5
    _, z2 = baseline.score(y2, method)
    np.testing.assert_array_equal(z1[:100], z2[:100])


@pytest.mark.parametrize("method", baseline.METHODS)
def test_missing_days_are_skipped_not_scored(method):
    y = seasonal_series(rng=np.random.default_rng(2))
    y[100] = np.nan
    _, z = baseline.score(y, method)
    assert np.isnan(z[100])
    assert np.isfinite(z[101:110]).all()


def test_stl_flags_a_spike_and_not_ordinary_days():
    y = seasonal_series(rng=np.random.default_rng(3))
    t = 120
    y[t] = 3 * WEEKLY[t % 7]
    expected, z = baseline.stl(y)
    assert expected[t] == pytest.approx(WEEKLY[t % 7], rel=0.15)
    assert z[t] > 6
    others = np.delete(z[85:], t - 85)
    assert np.nanmax(others) < 6


# ---------- detection ----------

def test_eligible_mask_drops_unsettled_and_truncated_days():
    days = calendar(date(2026, 1, 1), date(2026, 1, 31))
    mask = detect.eligible_mask(days, today=date(2026, 1, 31), settle_days=15,
                                truncated_days={date(2026, 1, 5)})
    eligible = [d for d, ok in zip(days, mask) if ok]
    assert eligible[-1] == date(2026, 1, 16)
    assert date(2026, 1, 5) not in eligible
    assert len(eligible) == 15


def test_severity_needs_both_z_and_excess_and_ignores_drops():
    assert detect.severity(200, 100, 10, "robust_z") == "high"
    assert detect.severity(105, 100, 5.0, "robust_z") == "medium"
    assert detect.severity(5, 1, 7, "robust_z") == "medium"   # z is high but only 4 extra
    assert detect.severity(2, 1, 9, "robust_z") is None        # 1 extra complaint: nothing
    assert detect.severity(10, 100, -20, "robust_z") is None   # drops are never flagged
    assert detect.severity(10, 1, float("nan"), "robust_z") is None


def test_flag_series_skips_recent_and_truncated_days():
    days = calendar(date(2026, 1, 5), date(2026, 1, 5) + timedelta(days=139))  # starts on a Monday
    y = seasonal_series()
    spike_old, spike_recent, spike_truncated = 112, 133, 119
    for i in (spike_old, spike_recent, spike_truncated):
        y[i] *= 4
    s = Series("total", "total", None, None, y)
    truncated = {days[spike_truncated]}
    mask = detect.eligible_mask(days, today=days[-1], settle_days=15, truncated_days=truncated)
    flags = detect.flag_series(s, days, "robust_z", mask, truncated)
    assert [f.day for f in flags] == [days[spike_old]]
    assert flags[0].severity == "high"


# ---------- lag ----------

def test_completeness_curve_and_settle_days():
    obs = []
    for d0 in range(10):
        day = date(2026, 10, 1) + timedelta(days=d0)
        for age, frac in [(1, 0.1), (3, 0.7), (7, 0.85), (15, 0.97), (20, 1.0)]:
            obs.append((day, day + timedelta(days=age), int(1000 * frac)))
    curve = lag.completeness_curve(obs)
    assert [p.age_days for p in curve] == [1, 3, 7, 15]
    assert curve[1].median_completeness == pytest.approx(0.7)
    assert lag.settle_days(curve) == 15


def test_settle_days_falls_back_when_the_curve_is_thin():
    assert lag.settle_days([]) == lag.DEFAULT_SETTLE_DAYS
    thin = [lag.LagPoint(3, 1, 0.99, 0.99)]   # only one day observed at that age
    assert lag.settle_days(thin) == lag.DEFAULT_SETTLE_DAYS


def test_completeness_curve_ignores_days_without_an_old_observation():
    day = date(2026, 11, 1)
    obs = [(day, day + timedelta(days=1), 10), (day, day + timedelta(days=5), 50)]
    assert lag.completeness_curve(obs) == []


# ---------- scope ----------

def test_scope_reasons_and_coverage():
    n = 200
    busy = Series("company_product|A|Card", "company_product", "A", "Card", np.full(n, 20.0))
    tiny = Series("company_product|B|Card", "company_product", "B", "Card", np.full(n, 1.0))
    new = np.zeros(n)
    new[-30:] = 50
    young = Series("company_product|C|Card", "company_product", "C", "Card", new)
    gone = np.zeros(n)
    gone[:100] = 50
    quiet = Series("company_product|D|Card", "company_product", "D", "Card", gone)
    series = [busy, tiny, young, quiet]
    decisions = {d.series_id: d.reason for d in scope.decide_all(series)}
    assert decisions == {busy.series_id: "scored", tiny.series_id: "below_volume_threshold",
                         young.series_id: "too_little_history", quiet.series_id: "inactive"}
    cov = scope.coverage(series, scope.decide_all(series))
    assert cov["scored_company_product_series"] == 1
    assert cov["volume_share_scored"] == pytest.approx(4000 / (4000 + 200 + 1500 + 5000), abs=1e-4)


# ---------- synthetic spikes ----------

def test_inject_adds_about_the_requested_excess_on_the_window_only():
    y = seasonal_series(weeks=12)
    rng = np.random.default_rng(0)
    spiked, mask = synthetic.inject(y, start=70, duration=3, multiplier=3.0, rng=rng)
    assert mask.sum() == 3 and mask[70:73].all()
    np.testing.assert_array_equal(spiked[~mask], y[~mask])
    expected_extra = 2.0 * WEEKLY[[70 % 7, 71 % 7, 72 % 7]]
    np.testing.assert_allclose(spiked[70:73] - y[70:73], expected_extra, rtol=0.25)


def test_inject_is_reproducible_with_a_seed():
    y = seasonal_series(weeks=12)
    a, _ = synthetic.inject(y, 70, 7, 2.0, np.random.default_rng(5))
    b, _ = synthetic.inject(y, 70, 7, 2.0, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_event_starts_are_spaced_and_inside_the_eligible_range():
    eligible = np.ones(400, dtype=bool)
    eligible[-15:] = False
    starts = synthetic.event_starts(400, eligible, 7, np.random.default_rng(1))
    assert starts and starts[0] >= synthetic.WARMUP
    assert all(b - a >= synthetic.SPACING for a, b in zip(starts, starts[1:]))
    assert all(eligible[s:s + 7].all() for s in starts)


def test_threshold_at_fpr():
    z = [np.arange(1000, dtype=float)]
    assert synthetic.threshold_at_fpr(z, 0.01) == pytest.approx(989.01)


def test_evaluate_catches_big_spikes_and_reports_buckets():
    rng = np.random.default_rng(11)
    ys = [seasonal_series(weeks=56, rng=rng, scale=s) for s in (0.3, 3.0)]
    eligible = np.ones(len(ys[0]), dtype=bool)
    eligible[-15:] = False
    res = synthetic.evaluate(ys, [25.0, 250.0], eligible, "robust_z",
                             target_fpr=0.01, sizes=(1.5, 5.0), durations=(1,))
    overall = {r["size"]: r for r in res.rows if r["bucket"] == "all"}
    assert overall[5.0]["recall"] == 1.0
    assert overall[5.0]["recall"] >= overall[1.5]["recall"]
    assert overall[5.0]["fpr"] <= 0.02
    assert {r["bucket"] for r in res.rows} == {"20-100/day", "100-1000/day", "all"}


# ---------- pipeline (temp DuckDB with minimal marts) ----------

def _fake_warehouse(path, days, series_counts, truncated=()):
    """marts.* shaped like dbt's output, plus the meta tables ingestion writes."""
    from cfpb_platform import warehouse

    con = warehouse.connect(str(path))
    con.execute("CREATE SCHEMA marts")
    con.execute("CREATE TABLE marts.dim_date AS SELECT cast(strftime(d, '%Y%m%d') AS INTEGER) AS date_key, "
                "d AS date_day FROM (SELECT unnest(generate_series(?::date, ?::date, interval 1 day))::date AS d)",
                [days[0], days[-1]])
    con.execute("CREATE TABLE marts.dim_company (company_key VARCHAR, company_name VARCHAR)")
    con.execute("CREATE TABLE marts.dim_product (product_key VARCHAR, product VARCHAR)")
    con.execute("CREATE TABLE marts.fct_complaints (complaint_id VARCHAR, date_received_key INTEGER, "
                "company_key VARCHAR, product_key VARCHAR)")
    rows, cid = [], 0
    for (company, product), y in series_counts.items():
        con.execute("INSERT INTO marts.dim_company SELECT ?, ? WHERE NOT EXISTS "
                    "(SELECT 1 FROM marts.dim_company WHERE company_key = ?)", [company, company, company])
        con.execute("INSERT INTO marts.dim_product SELECT ?, ? WHERE NOT EXISTS "
                    "(SELECT 1 FROM marts.dim_product WHERE product_key = ?)", [product, product, product])
        for d, n in zip(days, y):
            for _ in range(int(n)):
                cid += 1
                rows.append((str(cid), int(d.strftime("%Y%m%d")), company, product))
    con.executemany("INSERT INTO marts.fct_complaints VALUES (?, ?, ?, ?)", rows)
    con.execute("INSERT INTO meta.ingest_runs (run_id, started_at, status) VALUES ('r1', now(), 'success')")
    for d in truncated:
        con.execute("INSERT INTO meta.ingest_day_log (run_id, day, fetched, reported_total, inserted, "
                    "updated, truncated, loaded_at) VALUES ('r1', ?, 0, 0, 0, 0, true, now())", [d])
    return con


def test_pipeline_end_to_end(tmp_path):
    from cfpb_platform.anomalies import pipeline

    start = date(2026, 1, 5)
    days = calendar(start, start + timedelta(days=139))
    busy = seasonal_series(rng=np.random.default_rng(4), scale=0.2)
    busy[112] = 4 * busy[112] + 40        # an old spike that should be flagged
    tiny = np.zeros(140)
    tiny[::10] = 1
    con = _fake_warehouse(tmp_path / "w.duckdb", days,
                          {("A", "Card"): busy, ("B", "Card"): tiny},
                          truncated=[days[100]])

    _, n = pipeline.compute_lag_curve(con)
    assert n == 15                         # no ingest history: the default
    decisions, cov = pipeline.compute_scope(con)
    reasons = {d.series_id: d.reason for d in decisions}
    assert reasons["company_product|A|Card"] == "scored"
    assert reasons["company_product|B|Card"] == "below_volume_threshold"
    assert cov["scored_company_product_series"] == 1

    today = days[-1]
    first = pipeline.compute_flags(con, "robust_z", today)
    assert first["first_run"] and first["series_scored"] == 3   # A|Card, product|Card, total
    flagged = con.execute("SELECT DISTINCT day FROM anomaly.flags").fetchall()
    assert (days[112],) in flagged
    assert all(d <= today - timedelta(days=15) and d != days[100] for (d,) in flagged)

    again = pipeline.compute_flags(con, "robust_z", today)
    assert not again["first_run"] and again["new_flags"] == 0 and again["new_high"] == []


# ---------- Dagster wiring ----------

def test_daily_refresh_runs_detection_but_not_the_eval():
    from dagster import AssetKey

    from cfpb_platform.orchestration.definitions import defs

    daily = defs.resolve_job_def("daily_refresh").asset_layer.selected_asset_keys
    assert {AssetKey(["anomaly", k]) for k in ("lag_curve", "series_scope", "flags")} <= daily
    assert AssetKey(["anomaly", "eval"]) not in daily
    assert defs.resolve_job_def("anomaly_eval").asset_layer.selected_asset_keys == {AssetKey(["anomaly", "eval"])}


def test_warn_check_is_quiet_on_first_run_then_warns_on_new_high_flags(tmp_path):
    import dagster as dg

    from cfpb_platform.orchestration.anomaly_assets import (
        anomaly_flags, anomaly_lag_curve, anomaly_series_scope,
    )
    from cfpb_platform.orchestration.resources import DuckDBWarehouse

    start = date(2026, 1, 5)
    days = calendar(start, start + timedelta(days=139))
    y = seasonal_series(rng=np.random.default_rng(8), scale=0.2)
    y[112] = 4 * y[112] + 40
    path = tmp_path / "w.duckdb"
    _fake_warehouse(path, days, {("A", "Card"): y}).close()

    def run(today):
        cfg = {"today": today.isoformat()}
        return dg.materialize(
            [anomaly_lag_curve, anomaly_series_scope, anomaly_flags],
            resources={"warehouse": DuckDBWarehouse(db_path=str(path))},
            run_config={"ops": {"anomaly__series_scope": {"config": cfg},
                                "anomaly__flags": {"config": cfg}}},
        )

    def check(result):
        (ev,) = result.get_asset_check_evaluations()
        return ev

    first = run(days[-1])
    assert first.success and check(first).passed           # initial backfill of flags: no alert

    import duckdb
    con = duckdb.connect(str(path))
    con.execute("INSERT INTO marts.fct_complaints SELECT 'x' || i, ?, 'A', 'Card' FROM range(200) t(i)",
                [int(days[120].strftime("%Y%m%d"))])
    con.close()
    second = run(days[-1] + timedelta(days=5))               # day 120 has now settled
    ev = check(second)
    assert second.success and not ev.passed                 # the run succeeds; the check only warns
    assert ev.severity == dg.AssetCheckSeverity.WARN
    assert ev.metadata["new_high_count"].value >= 1


def test_pipeline_with_nothing_in_scope_writes_empty_tables(tmp_path):
    """60 days of history (the warehouse before the backfill): nothing qualifies, nothing crashes."""
    from cfpb_platform.anomalies import pipeline

    days = calendar(date(2026, 10, 1), date(2026, 11, 29))
    con = _fake_warehouse(tmp_path / "w.duckdb", days, {("A", "Card"): np.full(60, 30.0)})
    pipeline.compute_lag_curve(con)
    decisions, _ = pipeline.compute_scope(con)
    assert {d.reason for d in decisions} == {"too_little_history"}
    summary = pipeline.compute_flags(con, "robust_z", days[-1])
    assert summary["series_scored"] == 0 and summary["flags"] == 0
    assert con.execute("SELECT count(*) FROM anomaly.flags").fetchone()[0] == 0


def test_evaluate_gives_the_same_answer_in_parallel():
    rng = np.random.default_rng(12)
    ys = [seasonal_series(weeks=40, rng=rng, scale=s) for s in (0.3, 1.0, 3.0)]
    eligible = np.ones(len(ys[0]), dtype=bool)
    kw = dict(target_fpr=0.01, sizes=(2.0,), durations=(1, 3))
    one = synthetic.evaluate(ys, [25.0, 80.0, 250.0], eligible, "robust_z", **kw)
    many = synthetic.evaluate(ys, [25.0, 80.0, 250.0], eligible, "robust_z", workers=2, **kw)
    assert one.rows == many.rows and one.threshold == many.threshold


def test_eval_keeps_one_run_per_target_fpr(tmp_path):
    import csv
    from datetime import datetime

    import duckdb

    from cfpb_platform.anomalies import store

    row = {"method": "robust_z", "size": 3.0, "duration": 1, "bucket": "all", "recall": 0.5,
           "precision": 0.5, "fpr": 0.005, "event_recall": 0.5, "injected_days": 10, "events": 10}
    con = duckdb.connect(str(tmp_path / "w.duckdb"))
    store.write_eval(con, [row], {"robust_z": 4.6}, 0.005, datetime(2026, 12, 1))
    store.write_eval(con, [row], {"robust_z": 7.5}, 0.001, datetime(2026, 12, 1))
    store.write_eval(con, [row, row], {"robust_z": 7.6}, 0.001, datetime(2026, 12, 2))
    assert con.execute("SELECT target_fpr, count(*), max(threshold) FROM anomaly.eval "
                       "GROUP BY 1 ORDER BY 1").fetchall() == [(0.001, 2, 7.6), (0.005, 1, 4.6)]

    # A saved CSV replaces only its own rate.
    path = tmp_path / "eval.csv"
    cols = ["method", "threshold", "target_fpr", "size", "duration", "bucket", "recall",
            "precision", "fpr", "event_recall", "injected_days", "events", "evaluated_at"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for b in ("all", "5-20/day", "20-100/day"):
            w.writerow([row["method"], 4.575, 0.005, 3.0, 1, b, 0.52, 0.51, 0.005, 0.52, 10, 10,
                        "2026-12-01 21:21:57"])
    assert store.import_eval_csv(con, str(path)) == 3
    assert con.execute("SELECT target_fpr, count(*), max(threshold) FROM anomaly.eval "
                       "GROUP BY 1 ORDER BY 1").fetchall() == [(0.001, 2, 7.6), (0.005, 3, 4.575)]
