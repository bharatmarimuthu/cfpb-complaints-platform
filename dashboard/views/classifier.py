import altair as alt
import pandas as pd
import streamlit as st

import common

b = common.bundle()
common.header(
    b, "Can Claude label a complaint from the consumer's own words?",
    "Each CFPB complaint comes with the product and issue the consumer picked on the form, and "
    "many come with a written narrative. Given only the narrative, a model has to pick the "
    "same product and issue. Scored on 999 held-out narratives from CFPB's July 2026 archive. "
    "Results are fixed; this page makes no live model calls.")

metrics = b["classifier_metrics"]
runs = b["classifier_runs"]
conf = b["classifier_confusion"]
narr = b["narratives_test"].copy()
if metrics.empty:
    st.info("No classifier results in this data.")
    st.stop()

NAMES = {"baseline": "TF-IDF baseline",
         "v1": "Claude v1 (zero-shot)",
         "v2": "Claude v2 (+ hint)"}
VERSIONS = [v for v in NAMES if v in set(metrics.version)]
VCOLORS = alt.Scale(domain=[NAMES[v] for v in VERSIONS], range=common.SERIES[:len(VERSIONS)])

# ---------- summary ----------
ov = metrics[metrics.label == "__overall__"].pivot_table(
    index="version", columns="level", values=["accuracy", "macro_f1"])
summary = pd.DataFrame({
    "Classifier": [NAMES.get(v, v) for v in ov.index],
    "Product acc.": ov[("accuracy", "product")].values,
    "Product F1": ov[("macro_f1", "product")].values,
    "Issue acc.": ov[("accuracy", "issue")].values,
    "Issue F1": ov[("macro_f1", "issue")].values,
}, index=ov.index)
summary["Cost"] = runs.set_index("version").reindex(ov.index).cost_usd.fillna(0).values
summary = summary.reindex(VERSIONS)
st.dataframe(summary, hide_index=True, width="stretch", column_config={
    c: st.column_config.NumberColumn(format="%.3f") for c in summary.columns[1:5]} | {
    "Cost": st.column_config.NumberColumn(format="$%.2f", help="For all 999 test narratives")})
model = runs[runs.version != "baseline"].model.dropna()
st.caption(f"Baseline: TF-IDF + logistic regression trained on 9,003 narratives. Claude: "
           f"{model.iloc[0] if len(model) else 'n/a'}, effort low, answers limited to CFPB's own "
           "label list; v2 adds one paragraph about how collection disputes are filed. F1 is "
           "macro-F1, which weighs every class equally, so it rewards getting rare products "
           "right. Issue is scored as the product/issue pair (118 possible).")

# ---------- per-product F1 ----------
st.subheader("F1 by product")
pp = metrics[(metrics.level == "product") & (metrics.label != "__overall__")].copy()
pp["Product"] = pp.label.map(common.short_product)
pp["Classifier"] = pp.version.map(NAMES)
prod_order = list(pp[pp.version == "baseline"].sort_values("support", ascending=False).Product)
common.chart(alt.Chart(pp).mark_bar(size=7).encode(
    y=alt.Y("Product:N", sort=prod_order, title=None),
    yOffset=alt.YOffset("Classifier:N", sort=[NAMES[v] for v in VERSIONS]),
    x=alt.X("f1:Q", title="F1", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("Classifier:N", title=None, scale=VCOLORS, sort=[NAMES[v] for v in VERSIONS],
                    legend=alt.Legend(orient="top", direction="vertical")),
    tooltip=["Classifier:N", "label:N", alt.Tooltip("f1:Q", format=".3f"),
             alt.Tooltip("precision:Q", format=".3f"), alt.Tooltip("recall:Q", format=".3f"),
             alt.Tooltip("support:Q", title="Test narratives")],
).properties(height=480))
st.caption("Products sorted by how many test narratives they have. Claude does far better on the "
           "small products the baseline rarely saw in training.")

# ---------- the debt collection story ----------
DC, CR = "Debt collection", "Credit reporting or other personal consumer reports"
cell = conf[(conf.true_product == DC) & (conf.pred_product == CR)].set_index("version").n
dc_total = metrics[(metrics.level == "product") & (metrics.label == DC)].set_index("version")
if {"v1", "v2"} <= set(cell.index) and {"v1", "v2"} <= set(dc_total.index):
    st.subheader("The one prompt change: debt collection")
    a, b2 = int(cell["v1"]), int(cell["v2"])
    st.markdown(
        f"Zero-shot Claude (v1) labeled **{a} of {int(dc_total.support['v1'])}** debt-collection "
        f"complaints as credit reporting. These narratives dispute a collection account *on a "
        f"credit report*, and in this archive almost all of them were filed under debt "
        f"collection. Prompt v2 adds one paragraph saying so. It was tested on a validation "
        f"sample from the training data, never on this test set, and cut the mix-up to "
        f"**{b2}**: debt-collection F1 went from {dc_total.f1['v1']:.2f} to "
        f"{dc_total.f1['v2']:.2f}, and product accuracy overtook the baseline.")

# ---------- confusion ----------
st.subheader("Where each classifier goes wrong")
ver = st.segmented_control("Classifier", VERSIONS, default=VERSIONS[-1],
                           format_func=lambda v: {"baseline": "Baseline"}.get(v, f"Claude {v}"),
                           key="conf_ver") or VERSIONS[-1]
cm = conf[conf.version == ver].copy()
cm["True"] = cm.true_product.map(common.short_product)
cm["Predicted"] = cm.pred_product.map(common.short_product)
cm["share"] = cm.n / cm.groupby("true_product").n.transform("sum")
axis_order = prod_order
heat = alt.Chart(cm).encode(
    x=alt.X("Predicted:N", sort=axis_order, title="Predicted", axis=alt.Axis(labelAngle=-40)),
    y=alt.Y("True:N", sort=axis_order, title="True product (consumer's choice)"))
common.chart(alt.layer(
    heat.mark_rect(stroke=common.SURFACE, strokeWidth=2).encode(
        color=alt.Color("share:Q", title="Share of the true product",
                        scale=alt.Scale(range=common.SEQ, domain=[0, 1]),
                        legend=alt.Legend(format="%", orient="bottom")),
        tooltip=["True:N", "Predicted:N", alt.Tooltip("n:Q", title="Narratives"),
                 alt.Tooltip("share:Q", format=".0%")]),
    heat.mark_text(fontSize=10).encode(
        text="n:Q",
        color=alt.condition("datum.share > 0.5", alt.value("#ffffff"), alt.value("#0b0b0b"))),
).properties(height=440))

# ---------- browser ----------
st.subheader("Browse the test narratives")
st.markdown(
    f"{len(narr):,} narratives with the consumer's labels and each classifier's answer. "
    "Narratives the model flagged as possibly containing personal information are left out.")
narr["v2_ok"] = narr.v2_product == narr["product"]
narr["base_ok"] = narr.baseline_product == narr["product"]
c1, c2 = st.columns([1, 1])
SHOW = {"All": None, "Claude v2 wrong": ~narr.v2_ok, "Baseline wrong": ~narr.base_ok,
        "They disagree": narr.v2_product != narr.baseline_product}
show = c1.selectbox("Show", list(SHOW))
prod = c2.selectbox("True product", ["All products", *sorted(
    narr["product"].dropna().unique(), key=common.short_product)],
    format_func=lambda p: p if p == "All products" else common.short_product(p))
q = st.text_input("Search the narrative text", placeholder="e.g. identity theft")
view = narr if SHOW[show] is None else narr[SHOW[show]]
if prod != "All products":
    view = view[view["product"] == prod]
if q:
    view = view[view.narrative.str.contains(q, case=False, regex=False, na=False)]

grid = pd.DataFrame({
    "Complaint": view.complaint_id.map(common.COMPLAINT_URL.format),
    "Received": view.date_received,
    "Company": view.company.map(common.short_company),
    "State": view.state.map(common.state_label),
    "True product": view["product"].map(common.short_product),
    "Baseline": view.baseline_product.map(common.short_product),
    "Claude v2": view.v2_product.map(common.short_product),
})
sel = st.dataframe(grid, hide_index=True, width="stretch", height=300, on_select="rerun",
                   selection_mode="single-row", key="narr_table", column_config={
    "Complaint": st.column_config.LinkColumn(display_text=r".*/detail/(\d+)",
                                             help="Opens the complaint on consumerfinance.gov"),
    "Received": st.column_config.DateColumn(format="MMM D, YYYY")})
st.caption(f"{len(view):,} shown. Select a row to read it.")
rows = sel.selection.rows if sel and sel.selection else []
if rows:
    r = view.iloc[rows[0]]
    with st.container(border=True):
        st.markdown(f"**Complaint {r.complaint_id}** · {common.short_company(r.company)} · "
                    f"{common.state_label(r.state)} · received {pd.Timestamp(r.date_received):%b %-d, %Y}")
        lab = pd.DataFrame({
            "": ["Consumer (truth)", "Baseline", "Claude v1", "Claude v2"],
            "Product": [r["product"], r.baseline_product, r.v1_product, r.v2_product],
            "Issue": [r.issue, r.baseline_issue, r.v1_issue, r.v2_issue]})
        st.dataframe(lab, hide_index=True, width="stretch")
        st.markdown(common.escape_md(r.narrative))
        st.caption("Text as published by CFPB, with its own XXXX redactions.")
