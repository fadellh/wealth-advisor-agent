"""
Wealth Advisor Agent -- chat-style presentation layer.

Hard rule for this file: ZERO business logic. It only:
  - selects a client
  - invokes WealthAdvisorApp
  - renders the agent's investigation as a chat timeline
  - collects HITL decisions via inline buttons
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


# ============================================================================
# Page setup
# ============================================================================

st.set_page_config(
    page_title="Wealth Advisor Agent",
    page_icon="💼",
    layout="wide",
)
st.title("💼 Wealth Advisor Agent")
st.caption(
    "Multi-agent system: an AI investigator that uses tools to surface "
    "anomalies, pauses for human review, then drafts an advisory report."
)


# ============================================================================
# Session state initialization
# ============================================================================

def _init_state() -> None:
    defaults = {
        "selected_client": None,
        "hitl_holder": {},          # anomaly_id -> "keep" | "dismiss"
        "pending_anomalies": [],     # populated when HITL pause hit
        "pending_ctx": None,         # ctx at moment of HITL pause (for rendering)
        "result_ctx": None,          # final ctx after orchestrator completes
        "llm_provider_name": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _reset_run() -> None:
    st.session_state.hitl_holder = {}
    st.session_state.pending_anomalies = []
    st.session_state.pending_ctx = None
    st.session_state.result_ctx = None


# ============================================================================
# Sidebar -- client picker
# ============================================================================

clients = json.loads((DATA_DIR / "clients.json").read_text())
ltm_data = json.loads((DATA_DIR / "long_term_memory.json").read_text())


def _tier_badge(cid: str) -> str:
    h = ltm_data.get(cid, {}).get("history", [])
    if not h:
        return "🆕 New client"
    if len(h) <= 2:
        return "📅 Few weeks"
    return "📚 Long-time"


with st.sidebar:
    st.header("Run a session")

    options = list(clients.keys())
    sel = st.radio(
        "Client",
        options=options,
        format_func=lambda cid: (
            f"{cid} — {clients[cid]['name']}\n\n{_tier_badge(cid)}"
        ),
        index=options.index(st.session_state.selected_client) if st.session_state.selected_client in options else 0,
    )

    st.divider()
    if st.button("▶ Run analysis", type="primary", use_container_width=True):
        _reset_run()
        st.session_state.selected_client = sel
        st.rerun()

    if st.session_state.result_ctx or st.session_state.pending_ctx:
        if st.button("↻ Start new session", use_container_width=True):
            _reset_run()
            st.rerun()

    st.divider()
    st.markdown("**LLM provider**")
    provider_in_use = st.session_state.llm_provider_name or "(not yet invoked)"
    st.code(provider_in_use, language="text")
    st.caption(
        "Default is `mock` -- a deterministic templated provider. Set "
        "`GROQ_API_KEY` and reload to use the live Groq Llama-3.3 model."
    )


# ============================================================================
# Helpers to render the conversation
# ============================================================================

AGENT_AVATARS = {
    "orchestrator": "🧭",
    "data_fetcher": "🔍",
    "analyzer": "🧮",
    "insight": "✍️",
}


def _render_data_fetcher(ctx) -> None:
    with st.chat_message("assistant", avatar=AGENT_AVATARS["data_fetcher"]):
        st.markdown("**DataFetcherAgent**")
        cols = st.columns(3)
        cols[0].metric("Transactions fetched", len(ctx.transactions))
        cols[1].metric(
            "Market context",
            "loaded" if ctx.market_context else "unavailable",
        )
        cols[2].metric(
            "Prior sessions",
            ctx.historical_summary.past_anomaly_count
            if ctx.historical_summary else 0,
            help="Total anomalies seen across the client's prior sessions.",
        )
        if ctx.historical_summary:
            with st.expander("Historical context"):
                st.write(ctx.historical_summary.summary_text)


def _render_analyzer_investigation(ctx) -> None:
    """Render the AnalyzerAgent's tool-by-tool investigation."""
    tool_events = [
        t for t in ctx.trace
        if t.agent == "analyzer" and t.event.startswith("tool.")
    ]
    reasoning_event = next(
        (t for t in ctx.trace if t.event == "agent.analyzer.reasoning"),
        None,
    )

    with st.chat_message("assistant", avatar=AGENT_AVATARS["analyzer"]):
        st.markdown("**AnalyzerAgent** is investigating using its tools")
        if not tool_events:
            st.info(
                "Running deterministic detection (no LLM provider configured). "
                "Each statistical and rule-based detector was invoked once."
            )
        else:
            st.caption(
                f"The agent autonomously called {len(tool_events)} tool(s). "
                "Expand each to see arguments and decisions."
            )
            for i, ev in enumerate(tool_events, 1):
                tool_name = (
                    ev.event.replace("tool.", "").replace(".call", "")
                )
                with st.expander(f"Step {i}: `{tool_name}`"):
                    st.markdown("**Arguments**")
                    args = ev.payload.get("arguments", {})
                    st.json(args if args else {"_": "(no arguments)"})

        if reasoning_event:
            st.markdown("**Agent reasoning summary**")
            st.info(reasoning_event.payload.get("summary", ""))

        sev_counts = {"high": 0, "medium": 0, "low": 0}
        for a in ctx.anomalies:
            sev_counts[a.severity.value] += 1
        st.markdown("**Anomalies identified**")
        c1, c2, c3 = st.columns(3)
        c1.metric("HIGH", sev_counts["high"])
        c2.metric("MEDIUM", sev_counts["medium"])
        c3.metric("LOW", sev_counts["low"])


def _render_hitl_invitation(anomalies) -> None:
    with st.chat_message("assistant", avatar="🧭"):
        st.markdown(
            f"**Human Review Requested** — I found **{len(anomalies)}** "
            "items that may warrant attention. Please review each and decide "
            "whether to keep it in the advisory report."
        )


def _render_hitl_form(anomalies) -> None:
    with st.form("hitl_form"):
        decisions: dict[str, str] = {}
        for i, a in enumerate(anomalies, 1):
            st.markdown(f"##### Item {i}")
            cols = st.columns([4, 1])
            with cols[0]:
                sev_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}[a.severity.value]
                st.markdown(
                    f"{sev_emoji} **{a.detector}** "
                    f"_(severity: {a.severity.value}, score: {a.score:.2f})_"
                )
                st.write(a.explanation)
                with st.expander("Raw signal"):
                    st.json(a.raw_signal)
            with cols[1]:
                decisions[a.id] = st.radio(
                    "Decision",
                    options=["keep", "dismiss"],
                    key=f"hitl_radio_{a.id}",
                    label_visibility="collapsed",
                )
            st.divider()

        submitted = st.form_submit_button(
            "✓ Submit decisions",
            type="primary",
            use_container_width=True,
        )
        if submitted:
            st.session_state.hitl_holder.update(decisions)
            st.rerun()


def _render_post_hitl_summary(ctx) -> None:
    with st.chat_message("user", avatar="👤"):
        kept = [d for d in ctx.hitl_decisions if d.decision == "keep"]
        dismissed = [d for d in ctx.hitl_decisions if d.decision == "dismiss"]
        st.markdown(
            f"**Advisor's decisions:** kept {len(kept)}, dismissed {len(dismissed)}."
        )


def _render_insight(ctx) -> None:
    with st.chat_message("assistant", avatar=AGENT_AVATARS["insight"]):
        st.markdown("**InsightAgent** drafted the advisory report")
        if ctx.warnings:
            st.warning("Run warnings: " + ", ".join(ctx.warnings))


def _render_final_report(ctx) -> None:
    r = ctx.report
    if r is None:
        return

    risk_color = {
        "low": "🟢",
        "medium": "🟡",
        "high": "🔴",
    }[r.overall_risk_level.value]

    with st.chat_message("assistant", avatar="📋"):
        st.markdown("### Advisory Report")
        cols = st.columns(3)
        cols[0].metric("Risk level", f"{risk_color} {r.overall_risk_level.value.upper()}")
        cols[1].metric("Confidence", f"{r.confidence_score:.2f}")
        cols[2].metric("References history", "yes" if r.references_historical else "no")

        st.markdown("#### Executive Summary")
        st.write(r.executive_summary)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Top Concerns")
            if r.top_concerns:
                for c in r.top_concerns:
                    st.markdown(f"- {c}")
            else:
                st.write("_No material concerns._")
        with c2:
            st.markdown("#### Recommended Actions")
            for a in r.recommended_actions:
                st.markdown(f"- {a}")

        with st.expander("Full execution trace"):
            for t in ctx.trace:
                emoji = AGENT_AVATARS.get(t.agent, "•")
                dur = f" ({t.duration_ms:.0f}ms)" if t.duration_ms else ""
                st.code(f"{emoji} {t.agent:>14}  {t.event}{dur}", language="text")

        with st.expander("Raw JSON output"):
            st.code(
                json.dumps(ctx.model_dump(mode="json"), indent=2, default=str),
                language="json",
            )


# ============================================================================
# Main flow
# ============================================================================

if not st.session_state.selected_client:
    st.info("👈 Pick a client from the sidebar and click **Run analysis** to begin.")
    st.stop()


active_client = st.session_state.selected_client
client_meta = clients[active_client]


# Initial greeting message — the assistant introduces the session
with st.chat_message("assistant", avatar="🧭"):
    st.markdown(
        f"Starting analysis for **{client_meta['name']}** ({active_client}). "
        f"Profile: {client_meta['age']} y/o, **{client_meta['risk_profile']}** "
        f"risk, net worth **${client_meta['net_worth']:,.0f}**, "
        f"{_tier_badge(active_client)}."
    )


def _execute_run() -> None:
    """Invoke WealthAdvisorApp and capture either HITL pause or final ctx."""
    reviewer = StreamlitReviewer(holder=st.session_state.hitl_holder)
    llm = LLMTool(provider=get_default_provider())
    st.session_state.llm_provider_name = llm.provider_name
    app = WealthAdvisorApp(reviewer=reviewer, llm=llm, data_dir=DATA_DIR)
    try:
        ctx = app.run(active_client)
        st.session_state.result_ctx = ctx
        st.session_state.pending_anomalies = []
        st.session_state.pending_ctx = None
    except HITLPendingException as e:
        st.session_state.pending_anomalies = e.anomalies
        st.session_state.pending_ctx = e.ctx


# Drive the run when no result yet (idempotent — if already done, do nothing)
if st.session_state.result_ctx is None and not st.session_state.pending_anomalies:
    with st.status("Agents working...", expanded=False) as status:
        _execute_run()
        status.update(label="Pre-HITL phase complete", state="complete")


# === Render the pre-HITL conversation =======================================

pre_hitl_ctx = st.session_state.pending_ctx or st.session_state.result_ctx
if pre_hitl_ctx is not None:
    _render_data_fetcher(pre_hitl_ctx)
    _render_analyzer_investigation(pre_hitl_ctx)


# === HITL form (if paused) ===================================================

if st.session_state.pending_anomalies and st.session_state.result_ctx is None:
    _render_hitl_invitation(st.session_state.pending_anomalies)
    _render_hitl_form(st.session_state.pending_anomalies)
    st.stop()


# === Post-HITL: insight + final report ======================================

final_ctx = st.session_state.result_ctx
if final_ctx is not None:
    if final_ctx.hitl_decisions:
        _render_post_hitl_summary(final_ctx)
    elif not final_ctx.anomalies:
        with st.chat_message("assistant", avatar="🧭"):
            st.success(
                "No anomalies surfaced -- HITL was skipped. Proceeding directly "
                "to the advisory report."
            )

    _render_insight(final_ctx)
    _render_final_report(final_ctx)
