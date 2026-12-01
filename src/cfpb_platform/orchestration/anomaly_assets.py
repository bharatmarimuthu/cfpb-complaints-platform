"""Phase 7 assets: spike detection on daily complaint volume.

    raw/complaints  -> anomaly/lag_curve    -> anomaly/flags  (+ WARN check)
    marts/*         -> anomaly/series_scope ->
                                            -> anomaly/eval   (manual job only)

lag_curve, series_scope and flags are in the `anomalies` group, which runs
in daily_refresh after the marts (it costs nothing). The synthetic
evaluation refits STL tens of thousands of times, so it has its own
`anomaly_eval` group and job and runs only when launched by hand.

(No `from __future__ import annotations`: Dagster reads these type hints at runtime.)
"""
from datetime import date

from dagster import (
    AssetCheckResult,
    AssetCheckSeverity,
    AssetCheckSpec,
    AssetExecutionContext,
    AssetKey,
    Config,
    MaterializeResult,
    MetadataValue,
    asset,
)

from ..anomalies import pipeline, scope
from .resources import DuckDBWarehouse

GROUP = "anomalies"
EVAL_GROUP = "anomaly_eval"
MARTS = [AssetKey(["marts", m]) for m in ("fct_complaints", "dim_company", "dim_product", "dim_date")]

# The winner of the synthetic evaluation (README Phase 7).
DEFAULT_METHOD = "robust_z"


class AnomalyConfig(Config):
    method: str = DEFAULT_METHOD
    min_mean_per_day: float = scope.DEFAULT_MIN_MEAN_PER_DAY
    settle_days: int | None = None   # None: use the measured lag curve
    today: str | None = None         # YYYY-MM-DD; for tests and replays


def _today(config: AnomalyConfig) -> date:
    return date.fromisoformat(config.today) if config.today else date.today()


def _md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


@asset(key=["anomaly", "lag_curve"], group_name=GROUP, deps=[AssetKey(["raw", "complaints"])],
       kinds={"python", "duckdb"},
       description="How complete a day's count is at each age, and the settle_days (N) it implies.")
def anomaly_lag_curve(context: AssetExecutionContext, warehouse: DuckDBWarehouse) -> MaterializeResult:
    with warehouse.get_connection() as con:
        curve, n = pipeline.compute_lag_curve(con)
    rows = [[p.age_days, p.days_observed, round(p.median_completeness, 3),
             round(p.p10_completeness, 3)] for p in curve]
    return MaterializeResult(metadata={
        "settle_days": n,
        "curve": MetadataValue.md(_md_table(["age", "days", "median", "p10"], rows)),
    })


@asset(key=["anomaly", "series_scope"], group_name=GROUP, deps=MARTS, kinds={"python", "duckdb"},
       description="Every company x product, product and total series: scored, or skipped with a reason.")
def anomaly_series_scope(context: AssetExecutionContext, config: AnomalyConfig,
                         warehouse: DuckDBWarehouse) -> MaterializeResult:
    with warehouse.get_connection() as con:
        decisions, cov = pipeline.compute_scope(con, config.min_mean_per_day)
    reasons: dict[str, int] = {}
    for d in decisions:
        reasons[d.reason] = reasons.get(d.reason, 0) + 1
    return MaterializeResult(metadata={**cov, "min_mean_per_day": config.min_mean_per_day,
                                       "reasons": MetadataValue.json(reasons)})


@asset(key=["anomaly", "flags"], group_name=GROUP,
       deps=[AssetKey(["anomaly", "lag_curve"]), AssetKey(["anomaly", "series_scope"])],
       kinds={"python", "duckdb"},
       description="Spike flags on settled, untruncated days for every in-scope series.",
       check_specs=[AssetCheckSpec(
           "no_new_high_severity_anomalies", asset=AssetKey(["anomaly", "flags"]), blocking=False,
           description="WARN (never fail) when this run raised high-severity flags not seen before.")])
def anomaly_flags(context: AssetExecutionContext, config: AnomalyConfig,
                  warehouse: DuckDBWarehouse) -> MaterializeResult:
    with warehouse.get_connection() as con:
        summary = pipeline.compute_flags(con, config.method, _today(config), config.settle_days)
    new_high = summary["new_high"]
    # On the very first run every historical flag is "new"; that's a backfill, not an alert.
    passed = summary["first_run"] or not new_high
    check = AssetCheckResult(
        check_name="no_new_high_severity_anomalies",
        passed=passed,
        severity=AssetCheckSeverity.WARN,
        metadata={"new_high_count": len(new_high), "first_run": summary["first_run"],
                  "new_high": MetadataValue.md(_md_table(
                      ["series", "day", "observed", "expected", "z"], new_high[:25]))},
    )
    if new_high and not summary["first_run"]:
        context.log.warning(f"{len(new_high)} new high-severity anomaly flag(s); see anomaly.flags.")
    meta = {k: v for k, v in summary.items() if k != "new_high"}
    return MaterializeResult(metadata=meta, check_results=[check])


class EvalConfig(Config):
    target_fpr: float = 0.005
    seed: int = 7
    today: str | None = None
    # Evaluate down to this volume, below the scoring threshold, so the
    # results show where detection stops being useful. None: the scope in force.
    min_mean_per_day: float | None = 2.0
    workers: int = 6


@asset(key=["anomaly", "eval"], group_name=EVAL_GROUP,
       deps=[AssetKey(["anomaly", "series_scope"]), AssetKey(["anomaly", "lag_curve"])],
       kinds={"python", "duckdb"},
       description="Synthetic-spike evaluation of the robust-z and STL detectors. Manual only.")
def anomaly_eval(context: AssetExecutionContext, config: EvalConfig,
                 warehouse: DuckDBWarehouse) -> MaterializeResult:
    today = date.fromisoformat(config.today) if config.today else date.today()
    with warehouse.get_connection() as con:
        res = pipeline.run_eval(con, today, config.target_fpr, config.seed,
                                min_mean_per_day=config.min_mean_per_day, workers=config.workers)
    overall = [[r["method"], r["size"], r["duration"], r["recall"], r["precision"], r["fpr"]]
               for r in res["rows"] if r["bucket"] == "all"]
    return MaterializeResult(metadata={
        "thresholds": MetadataValue.json(res["thresholds"]),
        "series": res["series"], "scoreable_days": res["scoreable_days"],
        "overall": MetadataValue.md(_md_table(
            ["method", "size", "duration", "recall", "precision", "fpr"], overall)),
    })
