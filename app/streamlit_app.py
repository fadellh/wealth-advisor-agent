"""
Streamlit presentation layer.

Strict rule: zero business logic in this file. It only:
  - selects a client
  - invokes WealthAdvisorApp
  - renders results
  - collects HITL decisions via UI form
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from wealth_advisor.app import WealthAdvisorApp
from wealth_advisor.errors import HITLPendingException
from wealth_advisor.logging_config import setup_logging
from wealth_advisor.reviewers.streamlit_reviewer import StreamlitReviewer
from wealth_advisor.tools.llm import LLMTool, get_default_provider

setup_logging(level="INFO")

DATA_DIR = Path("data")


# --- Page setup --------------------------------------------------

st.set_page_config(page_title="Wealth Advisor Agent", layout="wide")
st.title("Wealth Advisor Agent")
st.caption("Multi-agent demo: ingest -> analyze -> human-in-the-loop -> synthesize.")


# --- Session state ----------------------------------------------

if "hitl_holder" not in st.session_state:
    st.session_state.hitl_holder = {}
if "result_ctx" not in st.session_state:
    st.session_state.result_ctx = None
if "pending_anomalies" not in st.session_state:
    st.session_state.pending_anomalies = []
if "selected_client" not in st.session_state:
    st.session_state.selected_client = None


# --- Sidebar: client picker -------------------------------------

with st.sidebar:
    st.header("Run a session")
    clients = json.loads((DATA_DIR / "clients.json").read_text())
    client_id = st.selectbox(
        "Client",
        options=list(clients.keys()),
        format_func=lambda cid: f"{cid} -- {clients[cid]['name']}",
    )
    if st.button("Run analysis", type="primary"):
        # Reset state for a new run
        st.session_state.hitl_holder = {}
        st.session_state.result_ctx = None
        st.session_state.pending_anomalies = []
        st.session_state.selected_client = client_id
        st.rerun()


# --- Main body --------------------------------------------------

if not st.session_state.selected_client:
    st.info("Pick a client and click **Run analysis** to start.")
    st.stop()

active_client = st.session_state.selected_client
st.subheader(f"Session for {active_client} -- {clients[active_client]['name']}")


def _run() -> None:
    reviewer = StreamlitReviewer(holder=st.session_state.hitl_holder)
    llm = LLMTool(provider=get_default_provider())
    app = WealthAdvisorApp(reviewer=reviewer, llm=llm, data_dir=DATA_DIR)
    try:
        ctx = app.run(active_client)
        st.session_state.result_ctx = ctx
        st.session_state.pending_anomalies = []
    except HITLPendingException as e:
        st.session_state.pending_anomalies = e.anomalies


# Drive the run (idempotent -- if already complete, _run returns immediately)
if st.session_state.result_ctx is None:
    _run()


# --- HITL form (if pending) -------------------------------------

pending = st.session_state.pending_anomalies
if pending and st.session_state.result_ctx is None:
    st.warning(f"HITL Checkpoint -- {len(pending)} anomaly to review")
    with st.form("hitl"):
        decisions: dict[str, str] = {}
        for a in pending:
            cols = st.columns([4, 1])
            with cols[0]:
                st.markdown(
                    f"**{a.detector}** -- severity `{a.severity.value}` "
                    f"-- score `{a.score:.2f}`"
                )
                st.write(a.explanation)
            with cols[1]:
                decisions[a.id] = st.radio(
                    "Decision",
                    options=["keep", "dismiss"],
                    key=f"d_{a.id}",
                    horizontal=False,
                    label_visibility="collapsed",
                )
        submitted = st.form_submit_button("Submit decisions", type="primary")
        if submitted:
            st.session_state.hitl_holder.update(decisions)
            st.rerun()


# --- Final report -----------------------------------------------

ctx = st.session_state.result_ctx
if ctx is not None and ctx.report is not None:
    st.success("Advisory report generated")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Executive Summary")
        st.write(ctx.report.executive_summary)

        st.subheader("Top Concerns")
        for c in ctx.report.top_concerns:
            st.markdown(f"- {c}")

        st.subheader("Recommended Actions")
        for a in ctx.report.recommended_actions:
            st.markdown(f"- {a}")

    with col2:
        st.metric("Risk level", ctx.report.overall_risk_level.value.upper())
        st.metric("Confidence", f"{ctx.report.confidence_score:.2f}")
        st.metric("Anomalies kept", len(ctx.anomalies))
        if ctx.warnings:
            st.warning("Warnings: " + ", ".join(ctx.warnings))

    with st.expander("Trace (execution flow)"):
        for t in ctx.trace:
            st.code(f"{t.timestamp.isoformat()}  {t.agent:>14}  {t.event}", language="text")

    with st.expander("Raw JSON output"):
        st.code(
            json.dumps(ctx.model_dump(mode="json"), indent=2, default=str),
            language="json",
        )
