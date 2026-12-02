"""CFPB Complaints Platform: public dashboard (Phase 8).

Run from the repo root, the same working directory Streamlit Cloud uses:

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))   # import data / common as top-level modules

import common  # noqa: E402

st.set_page_config(page_title="CFPB Complaints Platform", page_icon="📊", layout="wide",
                   initial_sidebar_state="auto")

VIEWS = Path(__file__).parent / "views"
pages = [
    st.Page(VIEWS / "overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page(VIEWS / "health.py", title="Pipeline health", icon=":material/monitor_heart:"),
    st.Page(VIEWS / "trends.py", title="Complaint trends", icon=":material/trending_up:"),
    st.Page(VIEWS / "anomalies.py", title="Anomalies", icon=":material/warning:"),
    st.Page(VIEWS / "evaluation.py", title="Anomaly evaluation", icon=":material/science:"),
    st.Page(VIEWS / "classifier.py", title="Narrative classifier", icon=":material/psychology:"),
]
nav = st.navigation(pages)

b = common.bundle()
common.banners(b)
with st.sidebar:
    st.caption(common.as_of_line(b))
    st.caption(f"[Source on GitHub]({common.REPO_URL}) · read-only, refreshed daily")
nav.run()
