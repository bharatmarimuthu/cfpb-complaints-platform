import altair as alt
import pandas as pd
import streamlit as st

import common

b = common.bundle()
settle = b.manifest.get("settle_days") or 15
common.header(
    b, "Volume spikes",
    "Each company × product pair, each product and the total get a daily complaint count. "
    "A day is flagged when it is far above the median of the same weekday over the previous "
    "8 weeks (a robust z-score), and only once the day has stopped growing.")

flags = b["anomaly_flags"].copy()
series = b["anomaly_series"]
if flags.empty:
    st.info("No spikes flagged in this data.")
    st.stop()


def label(row) -> str:
    if row.level == "total":
        return "All complaints"
    if row.level == "product":
        return f"All companies · {common.short_product(row['product'])}"
    return f"{common.short_company(row.company)} · {common.short_product(row['product'])}"


flags["series"] = flags.apply(label, axis=1)
flags["ratio"] = flags.observed / flags.expected
SEV = {"high": "High", "medium": "Medium"}
flags["Severity"] = flags.severity.map(SEV)

m1 = m2 = m3 = m4 = common.metric_row()
m1.metric("Flagged days", f"{len(flags):,}")
m2.metric("High severity", f"{(flags.severity == 'high').sum():,}")
m3.metric("Series with a flag", f"{flags.series_id.nunique():,}")
m4.metric("Settle days", settle,
          help="A day is scored once it is this old. CFPB keeps adding complaints to a day for "
               "about two weeks; scoring earlier "
               "would flag every recent day as a drop and miss real spikes.")

# ---------- filters + table ----------
f1, f2 = st.columns([1, 2])
sev = f1.multiselect("Severity", ["High", "Medium"], default=["High", "Medium"])
# Short labels so all four fit on a phone.
LEVELS = {"All": None, "Company": "company_product", "Product": "product", "Total": "total"}
level = f2.segmented_control("Level", list(LEVELS), default="All",
                             help="Company: one company's complaints about one product. Product: "
                                  "all companies for a product. Total: every complaint.") or "All"
shown = flags[flags.Severity.isin(sev)]
if LEVELS[level]:
    shown = shown[shown.level == LEVELS[level]]
shown = shown.sort_values("z", ascending=False)

table = shown[["series", "day", "observed", "expected", "ratio", "z", "Severity", "series_id"]]
pick = st.dataframe(
    table.drop(columns="series_id"), hide_index=True, width="stretch", height=250,
    on_select="rerun", selection_mode="single-row", key="flag_table",
    column_config={
        "series": st.column_config.TextColumn("Series", width="medium"),
        "day": st.column_config.DateColumn("Day", format="MMM D, YYYY"),
        "observed": st.column_config.NumberColumn("Complaints", format="%d"),
        "expected": st.column_config.NumberColumn("Expected", format="%.0f"),
        "ratio": st.column_config.NumberColumn("× expected", format="%.2f"),
        "z": st.column_config.NumberColumn("z", format="%.1f"),
    })
st.caption(f"{len(shown)} of {len(flags)} flags. Select a row to chart its series.")

# ---------- one series ----------
choices = (flags.groupby(["series_id", "series"]).z.max().sort_values(ascending=False)
           .reset_index())
ids = list(choices.series_id)
names = dict(zip(choices.series_id, choices.series))
rows = pick.selection.rows if pick and pick.selection else []
picked = table.iloc[rows[0]] if rows else None
if picked is not None:
    st.session_state["series_pick"] = picked.series_id
c1, c2 = st.columns([3, 1])
sid = c1.selectbox("Series", ids, format_func=names.get, key="series_pick")
span = c2.segmented_control("Show", ["6 months", "All"], default="6 months") or "6 months"

s = series[series.series_id == sid]
f = flags[flags.series_id == sid]
st.subheader(names[sid])
if s.empty:
    st.info("The daily history of this series isn't in the sample snapshot.")
else:
    # Centre on the selected flag, else this series' strongest one.
    if picked is not None and picked.series_id == sid:
        focus = picked.day
    else:
        focus = f.sort_values("z").day.iloc[-1] if len(f) else s.day.max()
    if span == "6 months":
        lo = max(s.day.min(), min(focus - pd.Timedelta(days=90), s.day.max() - pd.Timedelta(days=180)))
        s = s[(s.day >= lo) & (s.day <= lo + pd.Timedelta(days=180))]
        f = f[(f.day >= s.day.min()) & (f.day <= s.day.max())]
    end = series[series.series_id == sid].day.max()
    recent_from = end - pd.Timedelta(days=settle - 1)
    shade = alt.Chart(pd.DataFrame({"a": [recent_from], "b": [end]})).mark_rect(
        color=common.GRID, opacity=0.7).encode(x="a:T", x2="b:T")
    shade_text = alt.Chart(pd.DataFrame({"a": [recent_from]})).mark_text(
        text="still arriving", align="left", baseline="bottom", dx=0, dy=-3, fontSize=11,
        color=common.INK_2).encode(x="a:T", y=alt.value(0))
    long = s.melt(["day"], ["observed", "expected"], var_name="what", value_name="n")
    long["what"] = long.what.map({"observed": "Complaints", "expected": "Expected"})
    lines = alt.Chart(long).mark_line().encode(
        x=alt.X("day:T", title=None),
        y=alt.Y("n:Q", title="Complaints per day"),
        color=alt.Color("what:N", title=None, scale=alt.Scale(
            domain=["Complaints", "Expected"], range=[common.SERIES[0], common.MUTED])),
        strokeDash=alt.StrokeDash("what:N", legend=None, scale=alt.Scale(
            domain=["Complaints", "Expected"], range=[[1, 0], [4, 3]])),
        strokeWidth=alt.condition("datum.what == 'Expected'", alt.value(1.5), alt.value(2)),
    )
    hover = alt.Chart(s).mark_rule(opacity=0).encode(
        x="day:T",
        tooltip=[alt.Tooltip("day:T", format="%a %b %-d, %Y"),
                 alt.Tooltip("observed:Q", title="Complaints", format=","),
                 alt.Tooltip("expected:Q", title="Expected", format=",.0f"),
                 alt.Tooltip("z:Q", format=".1f")])
    pts = alt.Chart(f).mark_point(filled=True, size=90, stroke=common.SURFACE, strokeWidth=2).encode(
        x="day:T", y="observed:Q",
        shape=alt.Shape("Severity:N", title=None, sort=["High", "Medium"],
                        scale=alt.Scale(domain=["High", "Medium"], range=["diamond", "circle"])),
        fill=alt.Fill("Severity:N", title=None, sort=["High", "Medium"], scale=alt.Scale(
            domain=["High", "Medium"], range=[common.STATUS["critical"], common.STATUS["serious"]])),
        tooltip=[alt.Tooltip("day:T", format="%a %b %-d, %Y"), "Severity:N",
                 alt.Tooltip("observed:Q", title="Complaints", format=","),
                 alt.Tooltip("expected:Q", title="Expected", format=",.0f"),
                 alt.Tooltip("z:Q", format=".1f")])
    layers = [shade, lines, hover, pts, shade_text] if s.day.max() >= recent_from \
        else [lines, hover, pts]
    common.chart(alt.layer(*layers)
                 .resolve_scale(color="independent", shape="independent", fill="independent")
                 .properties(height=300))
    st.caption(f"Dashed line: the expected count (same-weekday median of the previous 8 weeks). "
               f"Points: flagged days. The last {settle} days are shaded: they are still filling "
               f"in, so they aren't scored yet.")

with st.expander("How severity is decided"):
    st.markdown("""
| Severity | z-score | And at least |
|---|---|---|
| Medium | ≥ 4.6 | 3 extra complaints |
| High | ≥ 7.5 | 10 extra complaints |

The thresholds give a 0.5% (medium) and 0.1% (high) false-positive rate on days without a
spike; see *Anomaly evaluation*. Only spikes are flagged, never drops. A lasting step up (like
Experian in October 2026) is flagged for a few weeks, until the 8-week median catches up.
""")
