"""Shared pieces for every page: cached data, the as-of line, banners, chart theme."""
from __future__ import annotations

import os
import re

import altair as alt
import pandas as pd
import streamlit as st

import data

REPO_URL = f"https://github.com/{data.REPO}"
CI_URL = f"{REPO_URL}/actions/workflows/ci.yml"
COMPLAINT_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/detail/{}"

# Reference palette (dataviz skill): categorical slots in fixed order, status
# colors reserved for state and always shown with a label.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
MUTED = "#898781"
INK_2 = "#52514e"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"]

PRODUCT_SHORT = {
    "Credit reporting or other personal consumer reports": "Credit reporting",
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting",
    "Checking or savings account": "Checking/savings",
    "Money transfer, virtual currency, or money service": "Money transfer",
    "Payday loan, title loan, personal loan, or advance loan": "Payday/personal loan",
    "Payday loan, title loan, or personal loan": "Payday/personal loan",
    "Credit card or prepaid card": "Credit/prepaid card",
    "Debt or credit management": "Debt management",
    "Vehicle loan or lease": "Vehicle loan",
}

COMPANY_SHORT = {
    "TRANSUNION INTERMEDIATE HOLDINGS, INC.": "TransUnion",
    "Experian Information Solutions Inc.": "Experian",
    "EQUIFAX, INC.": "Equifax",
    "CAPITAL ONE FINANCIAL CORPORATION": "Capital One",
    "JPMORGAN CHASE & CO.": "JPMorgan Chase",
    "BANK OF AMERICA, NATIONAL ASSOCIATION": "Bank of America",
    "WELLS FARGO & COMPANY": "Wells Fargo",
    "CITIBANK, N.A.": "Citibank",
    "SYNCHRONY FINANCIAL": "Synchrony",
    "Bread Financial Holdings, Inc.": "Bread Financial",
}
_SUFFIX = re.compile(r"[,\s]+(inc\.?|n\.a\.|llc|l\.p\.|corporation|corp\.?|company|"
                     r"co\.|& co\.|national association|financial corporation)$", re.I)


def short_product(p) -> str:
    return PRODUCT_SHORT.get(p, p) if isinstance(p, str) else "—"


def short_company(c) -> str:
    if not isinstance(c, str):
        return "—"
    if c in COMPANY_SHORT:
        return COMPANY_SHORT[c]
    out, prev = c.strip(), None
    while out != prev:
        prev, out = out, _SUFFIX.sub("", out).strip(" ,")
    return out.title() if out.isupper() and len(out) > 4 else out


def state_label(s) -> str:
    return "—" if not isinstance(s, str) or s in ("UNK", "") else s


def compact(n: float) -> str:
    n = float(n)
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= div:
            return f"{n / div:.2f}{suffix}" if suffix == "M" else f"{n / div:.1f}{suffix}"
    return f"{n:,.0f}"


def escape_md(text: str) -> str:
    """Show user-written text literally: no Markdown, links, HTML or LaTeX."""
    out = text or ""
    for ch in "\\`*_{}[]()<>#+-.!|$~":
        out = out.replace(ch, "\\" + ch)
    return out.replace("\n", "  \n")


@st.cache_data(ttl=3600, show_spinner=False)
def _load(source: str | None) -> data.Bundle:
    # `source` only keys the cache, so switching DASHBOARD_DATA reloads.
    return data.load()


def bundle() -> data.Bundle:
    with st.spinner("Fetching today's data from the pipeline…"):
        return _load(os.getenv("DASHBOARD_DATA"))


def fmt_time(ts) -> str:
    return pd.Timestamp(ts).strftime("%b %-d, %Y %H:%M UTC") if ts is not None else "unknown"


def as_of_line(b: data.Bundle) -> str:
    m = b.manifest
    through = pd.Timestamp(m["data_through"]).strftime("%b %-d, %Y") if m.get("data_through") else "—"
    return f"Data as of {fmt_time(b.as_of)} · complaints received through {through}"


def banners(b: data.Bundle) -> None:
    if b.source == "snapshot":
        st.warning(
            f"**Showing a bundled sample, not today's data.** The live data couldn't be loaded "
            f"({b.reason}). The sample is a trimmed export from {fmt_time(b.as_of)}, so some "
            f"tables are cut short.", icon="⚠️")
    elif b.stale_hours:
        st.info(f"The pipeline runs on a laptop and hasn't refreshed for "
                f"{b.stale_hours / 24:.0f} days. Everything shown is from the last run.", icon="ℹ️")


def header(b: data.Bundle, title: str, intro: str | None = None) -> None:
    st.title(title)
    st.caption(as_of_line(b))
    if intro:
        st.markdown(intro)


class _MetricRow:
    """Metrics in a wrapping row: four across on a desktop, two on a phone
    (st.columns would stack them one per line)."""

    def __init__(self, width: int = 150):
        self._row = st.container(horizontal=True, gap="medium")
        self._width = width

    def metric(self, *args, **kwargs):
        kwargs.setdefault("width", self._width)
        # Deltas here are context ("38 high"), not changes: no arrow, no red/green.
        kwargs.setdefault("delta_color", "off")
        kwargs.setdefault("delta_arrow", "off")
        return self._row.metric(*args, **kwargs)


def metric_row() -> _MetricRow:
    return _MetricRow()


def chart(c: alt.TopLevelMixin) -> None:
    st.altair_chart(c, width="stretch")


def _theme():
    font = 'system-ui, -apple-system, "Segoe UI", sans-serif'
    return alt.theme.ThemeConfig({
        "config": {
            "background": SURFACE,
            "font": font,
            "view": {"stroke": None},
            "range": {"category": SERIES},
            "axis": {"gridColor": GRID, "domainColor": "#c3c2b7", "tickColor": "#c3c2b7",
                     "labelColor": INK_2, "titleColor": INK_2, "labelFontSize": 11,
                     "titleFontSize": 12, "titleFontWeight": "normal"},
            # Band (category) axes: show every label; Vega's default culling hid every other one.
            "axisBand": {"labelOverlap": False, "labelLimit": 170},
            "axisXBand": {"labelAngle": 0},
            "axisXPoint": {"labelAngle": 0},
            "legend": {"labelColor": INK_2, "titleColor": INK_2, "orient": "top",
                       "labelFontSize": 11, "titleFontSize": 11},
            "title": {"color": "#0b0b0b", "fontSize": 13, "anchor": "start", "fontWeight": 600},
            "line": {"strokeWidth": 2},
            "bar": {"cornerRadiusEnd": 4},
            "point": {"size": 64, "filled": True},
        }
    })


alt.theme.register("cfpb", enable=True)(_theme)
