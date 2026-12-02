import altair as alt
import pandas as pd
import streamlit as st

import common

b = common.bundle()
common.header(
    b, "How well does spike detection work?",
    "Real spikes have no labels, so the evaluation makes some: it injects spikes of ×1.5 to ×5 "
    "the normal level, lasting 1, 3 or 7 days, into the history of about 200 series. Each "
    "method's threshold is set to the same false-positive rate on the untouched days, and the "
    "two are compared on how many injected spikes they catch.")

ev = b["anomaly_eval"]
METHODS = {"robust_z": "Robust z (used)", "stl": "STL"}
COLORS = alt.Scale(domain=list(METHODS.values()), range=common.SERIES[:2])

if ev.empty:
    st.info("No evaluation results in this data.")
else:
    ev = ev.assign(Method=ev.method.map(METHODS))
    rates = sorted(ev.target_fpr.unique(), reverse=True)
    names = {r: f"{r:.1%} false positives ({'medium' if r >= 0.005 else 'high'} threshold)"
             for r in rates}
    c1, c2 = st.columns(2)
    fpr = c1.radio("Calibrated at", rates, format_func=names.get, horizontal=False)
    dur = c2.segmented_control("Spike lasts", [1, 3, 7], default=1,
                               format_func=lambda d: f"{d} day{'s' if d > 1 else ''}") or 1
    e = ev[(ev.target_fpr == fpr)]
    th = e.groupby("Method").threshold.first()
    st.caption(" · ".join(f"{m} flags at z ≥ {t:.2f}" for m, t in th.items()))

    st.subheader("Recall by spike size")
    overall = e[(e.bucket == "all") & (e.duration == dur)].copy()
    overall["size_label"] = overall["size"].map(lambda x: f"×{x:g}")
    metric = "recall" if dur == 1 else "event_recall"
    base = alt.Chart(overall).encode(
        x=alt.X("size:Q", title="Injected spike (× the normal level)",
                scale=alt.Scale(domain=[1, 5.2], nice=False),
                axis=alt.Axis(values=sorted(ev["size"].unique()), labelExpr="'×' + datum.value",
                              grid=False)),
        y=alt.Y(f"{metric}:Q", title="Share of spikes caught" if dur > 1 else "Share of spike days caught",
                scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("Method:N", title=None, scale=COLORS),
        tooltip=["Method:N", "size_label:N", alt.Tooltip("recall:Q", title="Day recall", format=".2f"),
                 alt.Tooltip("event_recall:Q", title="Event recall", format=".2f"),
                 alt.Tooltip("precision:Q", format=".2f")])
    common.chart((base.mark_line() + base.mark_point(size=70)).properties(height=260))
    if dur > 1:
        st.caption("For multi-day spikes: the share with at least one day flagged.")

    st.subheader("Recall by series volume (×3 spike, 1 day)")
    order = ["2-5/day", "5-20/day", "20-100/day", "100-1000/day", "1000+/day"]
    vb = e[(e["size"] == 3) & (e.duration == 1) & (e.bucket != "all")]
    common.chart(alt.Chart(vb).mark_bar(size=18).encode(
        x=alt.X("bucket:N", title="Series volume (complaints per day)", sort=order),
        xOffset=alt.XOffset("Method:N"),
        y=alt.Y("recall:Q", title="Share of spike days caught", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        color=alt.Color("Method:N", title=None, scale=COLORS),
        tooltip=["Method:N", "bucket:N", alt.Tooltip("recall:Q", format=".2f"),
                 alt.Tooltip("injected_days:Q", title="Injected days")],
    ).properties(height=240))
    st.caption("Below 5 complaints a day a tripled day is mostly lost in the noise, so only "
               "series averaging at least 5 a day are scored.")

st.subheader("How long until a day stops growing?")
lag = b["lag_curve"]
if len(lag):
    settle = int(lag.settle_days.max())
    band = alt.Chart(lag).mark_area(color=common.SEQ[0], opacity=0.8).encode(
        x=alt.X("age_days:Q", title="Age of the day (days)"),
        y=alt.Y("p10_completeness:Q", title="Share of the final count", axis=alt.Axis(format="%")),
        y2="median_completeness:Q")
    line = alt.Chart(lag).mark_line(color=common.SERIES[0], point=True).encode(
        x="age_days:Q", y="median_completeness:Q",
        tooltip=[alt.Tooltip("age_days:Q", title="Age (days)"),
                 alt.Tooltip("median_completeness:Q", title="Median", format=".0%"),
                 alt.Tooltip("p10_completeness:Q", title="10th percentile", format=".0%"),
                 alt.Tooltip("days_observed:Q", title="Days observed")])
    rule = alt.Chart(pd.DataFrame({"x": [settle], "t": [f"scored from day {settle}"]})).encode(x="x:Q")
    common.chart(alt.layer(band, line, rule.mark_rule(color=common.INK_2, strokeDash=[4, 3]),
                           rule.mark_text(align="left", dx=4, y=12, color=common.INK_2,
                                          fontSize=11).encode(text="t:N"))
                 .properties(height=240))
    st.caption("Each run records the API's total for the last 21 days, so every day is seen at "
               "several ages. Line: median; band: 10th percentile to median.")

st.subheader("What gets scored")
cov = b["anomaly_coverage"]
if len(cov):
    tbl = pd.DataFrame({
        "Min/day": cov.min_mean_per_day.map(lambda x: f"{x:g}"),
        "Series scored": cov.series_scored,
        "Share of complaints": (cov.share_all * 100).round(1).map(lambda x: f"{x:.1f}%"),
        "Without bureaus": (cov.share_excl_bureaus * 100).round(1).map(lambda x: f"{x:.1f}%"),
    })
    st.dataframe(tbl, hide_index=True, width="stretch")
    st.caption("Company × product series averaging at least this many complaints a day. The "
               "cutoff in use is 5. The three credit bureaus file most complaints, so the share "
               "without them is the fairer measure of coverage.")
