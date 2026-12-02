import altair as alt
import pandas as pd
import streamlit as st

import common

b = common.bundle()
common.header(
    b, "Complaint trends",
    "What consumers complain about, about whom, from where, and how companies respond. "
    "Counts are by the day CFPB received the complaint.")

vol = b["daily_volume"]
comp = b["monthly_company"]
states = b["monthly_state"]
settle = b.manifest.get("settle_days") or 15

if vol.empty:
    st.info("No complaint data in this bundle.")
    st.stop()

products = sorted(vol["product"].unique(), key=lambda p: -vol[vol["product"] == p].complaints.sum())
f1, f2 = st.columns([1, 1])
product = f1.selectbox("Product", ["All products", *products],
                       format_func=lambda p: common.short_product(p) if p != "All products" else p)
period = f2.segmented_control("Period", ["3 months", "12 months", "All"], default="12 months") or "All"

end = vol.day.max()
start = {"3 months": end - pd.DateOffset(months=3), "12 months": end - pd.DateOffset(months=12),
         "All": vol.day.min()}[period]


def pick(df, date_col):
    out = df[df[date_col] >= (start if date_col == "day" else start.to_period("M").to_timestamp())]
    return out if product == "All products" else out[out["product"] == product]


v, c, s = pick(vol, "day"), pick(comp, "month"), pick(states, "month")

m1 = m2 = m3 = m4 = common.metric_row()
m1.metric("Complaints", common.compact(v.complaints.sum()), help=f"{v.complaints.sum():,.0f}")
if c.complaints.sum():
    m2.metric("Timely response", f"{c.timely.sum() / c.complaints.sum():.1%}")
    m3.metric("Money back", f"{c.monetary_relief.sum() / c.complaints.sum():.2%}")
    m4.metric("Still in progress", f"{c.in_progress.sum() / c.complaints.sum():.1%}")

# ---------- daily volume ----------
st.subheader("Complaints per day")
daily = v.groupby("day").complaints.sum().reset_index()
daily["avg7"] = daily.complaints.rolling(7, min_periods=7).mean()
recent_from = end - pd.Timedelta(days=settle - 1)
shade = alt.Chart(pd.DataFrame({"start": [recent_from], "end": [end]})).mark_rect(
    color=common.GRID, opacity=0.6).encode(x="start:T", x2="end:T")
shade_label = alt.Chart(pd.DataFrame({"day": [recent_from], "text": ["still arriving"]})).mark_text(
    align="left", baseline="bottom", dy=-3, color=common.INK_2, fontSize=11).encode(
    x="day:T", y=alt.value(0), text="text:N")
raw = alt.Chart(daily).mark_line(color=common.SEQ[1], strokeWidth=1).encode(
    x=alt.X("day:T", title=None), y=alt.Y("complaints:Q", title="Complaints per day"))
avg = alt.Chart(daily).mark_line(color=common.SERIES[0]).encode(
    x="day:T", y="avg7:Q",
    tooltip=[alt.Tooltip("day:T", format="%a %b %-d, %Y"),
             alt.Tooltip("complaints:Q", title="Complaints", format=","),
             alt.Tooltip("avg7:Q", title="7-day average", format=",.0f")])
common.chart(alt.layer(shade, raw, avg, shade_label).properties(height=260))
st.caption(f"Light line: each day. Dark line: 7-day average. CFPB keeps adding complaints to a "
           f"day for about two weeks, so the last {settle} days (shaded) will still grow.")

# ---------- companies ----------
st.subheader("Companies with the most complaints")
named = c[c.company != "All other companies"]
top = named.groupby("company").agg(
    complaints=("complaints", "sum"), timely=("timely", "sum")).nlargest(10, "complaints").reset_index()
top["name"] = top.company.map(common.short_company)
top["timely_rate"] = top.timely / top.complaints
common.chart(alt.Chart(top).mark_bar(color=common.SERIES[0]).encode(
    x=alt.X("complaints:Q", title="Complaints"),
    y=alt.Y("name:N", sort="-x", title=None),
    tooltip=[alt.Tooltip("company:N", title="Company"),
             alt.Tooltip("complaints:Q", format=","),
             alt.Tooltip("timely_rate:Q", title="Timely response", format=".1%")],
).properties(height=300))
st.caption("The three credit bureaus (Equifax, Experian, TransUnion) receive most complaints, "
           "almost all about credit reporting.")

# ---------- responses ----------
st.subheader("How companies responded")
OUTCOMES = {"closed_with_explanation": "Explanation", "non_monetary_relief": "Non-monetary relief",
            "monetary_relief": "Monetary relief", "in_progress": "In progress",
            "untimely_response": "Untimely"}
resp = named[named.company.isin(top.company)].groupby("company")[list(OUTCOMES)].sum()
resp = resp.div(resp.sum(axis=1), axis=0).reset_index().melt("company", var_name="k", value_name="share")
resp["outcome"] = resp.k.map(OUTCOMES)
resp["name"] = resp.company.map(common.short_company)
order = list(OUTCOMES.values())
common.chart(alt.Chart(resp).mark_bar(cornerRadiusEnd=0, stroke=common.SURFACE, strokeWidth=1).encode(
    x=alt.X("share:Q", title="Share of complaints", axis=alt.Axis(format="%"), stack="normalize"),
    y=alt.Y("name:N", title=None, sort=list(top.name)),
    color=alt.Color("outcome:N", title=None, sort=order,
                    scale=alt.Scale(domain=order, range=common.SERIES[:len(order)]),
                    legend=alt.Legend(columns=3, labelLimit=140)),
    order=alt.Order("order:Q"),
    tooltip=[alt.Tooltip("company:N", title="Company"), "outcome:N",
             alt.Tooltip("share:Q", format=".1%")],
).transform_calculate(order=f"indexof({order}, datum.outcome)").properties(height=360))

# ---------- states ----------
st.subheader("Where complaints come from")
by_state = s.groupby("state").complaints.sum().reset_index()
by_state["state"] = by_state.state.map(common.state_label)
by_state = by_state.groupby("state").complaints.sum().reset_index().sort_values(
    "complaints", ascending=False)
common.chart(alt.Chart(by_state.head(15)).mark_bar(color=common.SERIES[0]).encode(
    x=alt.X("complaints:Q", title="Complaints"),
    y=alt.Y("state:N", sort="-x", title=None),
    tooltip=["state:N", alt.Tooltip("complaints:Q", format=",")],
).properties(height=330))
with st.expander("All states and territories"):
    st.dataframe(by_state.rename(columns={"state": "State", "complaints": "Complaints"}),
                 hide_index=True, width="stretch")
st.caption("By the consumer's state. “—” is a complaint with no state given. "
           "ZIP codes are never published here.")
