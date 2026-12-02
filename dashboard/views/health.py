import altair as alt
import pandas as pd
import streamlit as st

import common

b = common.bundle()
common.header(
    b, "Pipeline health & data quality",
    "Every run is checked before its data is used. These charts come from the pipeline's own "
    "logs: Dagster's run history, the per-day load log, and every check result.")

runs = b["pipeline_runs"].copy()
days = b["ingest_days"].copy()
checks = b["check_results"].copy()
removals = b["removals"].copy()

# ---------- headline ----------
done = runs[runs.ended_at.notna()].sort_values("started_at")
c1 = c2 = c3 = c4 = common.metric_row()
if len(done):
    last = done.iloc[-1]
    c1.metric("Last finished run", f"{last.ended_at:%b %-d}",
              f"{last.status.title()} · {last.ended_at:%H:%M} UTC")
    ok = done[done.status == "SUCCESS"]
    c2.metric("Successful runs", f"{len(ok)} of {len(done)}",
              f"median {ok.duration_s.median() / 60:.0f} min" if len(ok) else None)
mismatch = days[(days.fetched != days.reported_total) | days.truncated]
c3.metric("Day loads checked", f"{len(days):,}", f"{len(mismatch)} incomplete",
          help="Loads where the fetched count differed from the API's total, or the day was "
               "truncated.")
c4.metric("Removed by CFPB", f"{removals.removed.sum():,.0f}", "marked, not deleted")

# ---------- runs ----------
st.subheader("Daily runs")
STATUS_LABEL = {"SUCCESS": "Succeeded", "FAILURE": "Failed", "CANCELED": "Canceled"}
if len(done):
    done["minutes"] = done.duration_s / 60
    done["result"] = done.status.map(STATUS_LABEL).fillna("Other")
    color = alt.Color("result:N", title=None, scale=alt.Scale(
        domain=["Succeeded", "Failed", "Canceled", "Other"],
        range=[common.STATUS["good"], common.STATUS["critical"], common.MUTED, common.MUTED]))
    common.chart(alt.Chart(done).mark_bar(size=10).encode(
        x=alt.X("started_at:T", title=None),
        y=alt.Y("minutes:Q", title="Duration (minutes)"),
        color=color,
        tooltip=[alt.Tooltip("started_at:T", title="Started", format="%b %-d %H:%M"),
                 alt.Tooltip("minutes:Q", title="Minutes", format=".1f"),
                 alt.Tooltip("result:N", title="Result")],
    ).properties(height=220))
    st.caption("A run pulls the last 21 days again (CFPB keeps adding to recent days), "
               "rebuilds the dbt models, re-scores spikes and exports this dashboard's data. "
               "Long bars are backfills.")
else:
    st.info("No finished runs in this data yet.")

# ---------- fetched vs reported ----------
st.subheader("Did every day load completely?")
st.markdown("For each day it loads, the pipeline compares the complaints it fetched with the "
            "total the API reports. A difference or a truncated day blocks the dbt build, so "
            "a partial load never reaches the charts.")
latest = days.sort_values("loaded_at").drop_duplicates("day", keep="last").sort_values("day")
if len(latest):
    base = alt.Chart(latest).encode(x=alt.X("day:T", title=None))
    line = base.mark_line(color=common.SERIES[0]).encode(
        y=alt.Y("reported_total:Q", title="Complaints reported by the API"),
        tooltip=[alt.Tooltip("day:T", format="%b %-d, %Y"),
                 alt.Tooltip("reported_total:Q", title="Reported", format=","),
                 alt.Tooltip("fetched:Q", title="Fetched", format=",")])
    layers = [line]
    bad = latest[(latest.fetched != latest.reported_total) | latest.truncated]
    if len(bad):
        layers.append(alt.Chart(bad).mark_point(color=common.STATUS["critical"], size=90).encode(
            x="day:T", y="reported_total:Q"))
    common.chart(alt.layer(*layers).properties(height=220))
    st.caption(f"Latest load of each day. {len(days):,} day loads in total, "
               f"{len(mismatch)} with a mismatch or truncation"
               + (" (red points)." if len(mismatch) else ": every load matched."))

# ---------- checks ----------
st.subheader("Check results per run")
if len(checks):
    checks["outcome"] = "Passed"
    checks.loc[~checks.passed & (checks.severity == "WARN"), "outcome"] = "Warning"
    checks.loc[~checks.passed & (checks.severity == "ERROR"), "outcome"] = "Failed"
    per_run = (checks.groupby("run_id")
               .agg(when=("evaluated_at", "min"),
                    **{o: ("outcome", lambda s, o=o: (s == o).sum())
                       for o in ("Passed", "Warning", "Failed")})
               .reset_index())
    long = per_run.melt(["run_id", "when"], var_name="outcome", value_name="checks")
    common.chart(alt.Chart(long).mark_bar(size=10, cornerRadiusEnd=0).encode(
        x=alt.X("when:T", title=None),
        y=alt.Y("checks:Q", title="Checks"),
        color=alt.Color("outcome:N", title=None, scale=alt.Scale(
            domain=["Passed", "Warning", "Failed"],
            range=[common.STATUS["good"], common.STATUS["warning"], common.STATUS["critical"]])),
        order=alt.Order("outcome:N", sort="descending"),
        tooltip=[alt.Tooltip("when:T", title="Run", format="%b %-d %H:%M"), "outcome:N", "checks:Q"],
    ).properties(height=200))
    st.caption("Three gates on the raw load, 41 dbt data tests and one spike warning, every run. "
               "Warnings never stop a run; failed gates stop the dbt build.")
    issues = checks[checks.outcome != "Passed"].sort_values("evaluated_at", ascending=False)
    if len(issues):
        with st.expander(f"{len(issues)} check{'s' if len(issues) != 1 else ''} that didn't pass"):
            st.dataframe(
                issues[["evaluated_at", "asset", "check_name", "outcome"]].rename(columns={
                    "evaluated_at": "When", "asset": "Asset", "check_name": "Check",
                    "outcome": "Result"}),
                hide_index=True, width="stretch")
else:
    st.info("No check results in this data.")

# ---------- removals ----------
st.subheader("Complaints CFPB took down")
st.markdown(
    "CFPB sometimes removes complaints it had already published. The pipeline marks them "
    "removed instead of deleting them, and keeps them out of every chart and count.")
if len(removals):
    top = removals.groupby("company").removed.sum().sort_values(ascending=False)
    keep = [c for c in top.index if c != "Other"][:2]
    removals["who"] = removals.company.where(removals.company.isin(keep), "Other").map(
        lambda c: c if c == "Other" else common.short_company(c))
    by_day = removals.groupby(["date_received", "who"]).removed.sum().reset_index()
    order = [common.short_company(c) for c in keep] + ["Other"]
    common.chart(alt.Chart(by_day).mark_bar(cornerRadiusEnd=0).encode(
        x=alt.X("date_received:T", title="Day the complaint was filed"),
        y=alt.Y("removed:Q", title="Complaints removed"),
        color=alt.Color("who:N", title=None, sort=order, scale=alt.Scale(domain=order,
                        range=common.SERIES[:len(order)])),
        tooltip=[alt.Tooltip("date_received:T", format="%b %-d, %Y"), "who:N",
                 alt.Tooltip("removed:Q", format=",")],
    ).properties(height=220))

    exp = removals[removals.company.str.startswith("Experian", na=False)
                   & (removals.date_received == pd.Timestamp("2026-10-06"))].removed.sum()
    series = b["anomaly_series"]
    now = series[(series.company.str.startswith("Experian", na=False))
                 & series["product"].str.startswith("Credit reporting", na=False)
                 & (series.day == pd.Timestamp("2026-10-06"))].observed
    if exp and len(now):
        st.markdown(
            f"**Why it matters: Experian, October 6, 2026.** Earlier loads still counted "
            f"{exp:,} Experian complaints from that day that CFPB had since removed. That "
            f"inflated the day and triggered false spike flags on October 6 and 7. A one-time "
            f"re-pull of October 1 to November 8 marked them removed; Experian's credit "
            f"reporting count for the day is now **{int(now.iloc[0]):,}**, the same as the API "
            f"reports, and the false flags are gone.")
