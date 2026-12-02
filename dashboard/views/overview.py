import streamlit as st

import common

b = common.bundle()
common.header(
    b, "CFPB Complaints Platform",
    "An end-to-end data platform built on the US Consumer Financial Protection Bureau's public "
    "complaint database. Every day it pulls new and updated complaints from the CFPB API, "
    "checks the load, rebuilds a tested warehouse, flags unusual spikes in complaint volume, "
    "and publishes the numbers behind this dashboard. A separate experiment measures how well "
    "Claude labels complaints from the consumer's own words.")

vol = b["daily_volume"]
flags = b["anomaly_flags"]
runs = b["classifier_runs"]
metrics = b["classifier_metrics"]
overall = metrics[(metrics.level == "product") & (metrics.label == "__overall__")]
best = overall.sort_values("accuracy", ascending=False).head(1)

c1 = c2 = c3 = c4 = common.metric_row()
c1.metric("Complaints", common.compact(vol.complaints.sum()),
          help=f"{vol.complaints.sum():,.0f} complaints in the warehouse that CFPB still publishes.")
if len(vol):
    days = (vol.day.max() - vol.day.min()).days + 1
    c2.metric("Days", f"{days:,}",
              help=f"{vol.day.min():%b %-d, %Y} to {vol.day.max():%b %-d, %Y}")
else:
    c2.metric("Days", "—")
c3.metric("Spikes flagged", f"{len(flags):,}",
          f"{(flags.severity == 'high').sum()} high")
if len(best):
    c4.metric("Claude accuracy", f"{best.accuracy.iloc[0]:.3f}",
              f"baseline {overall[overall.version == 'baseline'].accuracy.max():.3f}",
              help=f"Product accuracy of the best classifier (prompt {best.version.iloc[0]}) "
                   "on 999 test narratives.")

st.subheader("How the data flows")
st.graphviz_chart("""
digraph {
  rankdir=TB; bgcolor="transparent"; nodesep=0.3; ranksep=0.3;
  node [shape=box style="rounded,filled" fillcolor="#f0efec" color="#c3c2b7"
        fontname="Helvetica" fontsize=12 fontcolor="#0b0b0b" margin="0.12,0.06"];
  edge [color="#898781" arrowsize=0.6];
  api   [label="CFPB API\\n(daily, 21-day re-pull)"];
  raw   [label="raw.complaints\\n+ quality gates"];
  dbt   [label="dbt: staging →\\nstar schema marts"];
  anom  [label="Spike detection\\n(robust z)"];
  arch  [label="Narratives archive\\n(FOIA, July 2026)"];
  ml    [label="Classifier eval\\n(TF-IDF vs Claude)"];
  exp   [label="Export: Parquet\\n+ manifest"];
  rel   [label="GitHub Release\\ndashboard-data"];
  app   [label="This dashboard" fillcolor="#cde2fb" color="#2a78d6"];
  api -> raw -> dbt -> anom -> exp;
  dbt -> exp; arch -> ml -> exp; exp -> rel -> app;
}
""", width="content")
st.caption("Orchestrated by Dagster on a schedule (daily 06:00 ET). The dashboard never touches "
           "the warehouse: it downloads a small daily export, so it stays fast and read-only.")

st.subheader("Built in eight phases")
st.markdown("""
1. **Ingestion:** incremental, idempotent pulls from the CFPB API into a raw layer, one day per query.
2. **Transformation:** dbt models from staging to a star schema, with data tests.
3. **Orchestration:** Dagster assets, a daily schedule, retries and lineage.
4. **Data quality gates:** blocking checks that stop a truncated or inconsistent load from reaching the marts.
5. **CI:** GitHub Actions runs every test and a full dbt build on synthetic data.
6. **Narrative classification:** Claude vs a TF-IDF baseline, scored on 999 labeled narratives.
7. **Spike detection:** daily volume per company and product, scored against its own history.
8. **This dashboard:** a daily Parquet export published to a GitHub Release and served by Streamlit.
""")

st.subheader("Stack")
st.markdown(
    "Python · DuckDB · dbt · Dagster · GitHub Actions · Claude API · scikit-learn · "
    "statsmodels · Streamlit · Altair")
st.markdown(f"[Source code and README]({common.REPO_URL}) · "
            f"[![CI]({common.CI_URL}/badge.svg)]({common.CI_URL})")
