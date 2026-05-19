"""
Wealth Advisor Agent -- chatbot presentation layer.

The user is a wealth advisor. They type to the AI like they would a colleague:

  Advisor: "Analyze Alex Chen"
  AI:      "Looking into Alex's recent activity..."
           [DataFetcher + AnalyzerAgent ReAct loop run]
           "I found 3 potential anomalies. Item 1/3: $22,000 wire to
            Singapore (HIGH severity). Should I keep this in the report
            or dismiss it?"
  Advisor: "keep"
  AI:      "Got it. Item 2/3: ..."
  ...
  AI:      [renders advisory report]
           "Any follow-up questions, or type 'new' to switch clients."
  Advisor: "Why was the Singapore wire flagged so high?"
  AI:      [LLM Q&A grounded in the session context]

Hard rule for this file: ZERO business logic. It only invokes
`WealthAdvisorApp` / `OrchestratorAgent`, parses user intent, and renders
chat messages.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st


# --- Lightweight .env loader (no python-dotenv dependency) ------------------
# If a .env file exists in the project root, load KEY=value lines into the
# process environment BEFORE any os.getenv() is called for LLM providers.
# This sidesteps shell-config issues ("I exported it but Streamlit can't see
# it") which are the most common LLM-app DX failure.

def _load_dotenv() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        # Strip optional surrounding quotes
        value = value.strip().strip('"').strip("'")
        # Don't overwrite values that are already in the real environment
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

from wealth_advisor.app import WealthAdvisorApp
from wealth_advisor.errors import ClientNotFoundError, HITLPendingException
from wealth_advisor.logging_config import setup_logging
from wealth_advisor.models import AnomalyDecision, SessionContext
from wealth_advisor.tools.llm import LLMTool, get_default_provider

setup_logging(level="INFO")

DATA_DIR = Path("data")


# ============================================================================
# Page setup
# ============================================================================

st.set_page_config(
    page_title="Wealth Advisor Agent",
    page_icon="💼",
    layout="centered",
)
st.title("💼 Wealth Advisor Agent")
st.caption(
    "An AI assistant for wealth advisors. I pre-screen each client's recent "
    "activity and surface items worth discussing at your next touchpoint."
)

with st.expander("ℹ️ How this works (supervised-AI assistant)", expanded=False):
    st.markdown(
        "**This is not a generic chatbot.** It is a *supervised-AI* assistant "
        "designed for compliance-grade review:\n\n"
        "- 🤖 **The AI investigates** — runs statistical detectors (z-score, IQR), "
        "evaluates firm risk rules (cross-border, off-hours, large outflow, "
        "new-beneficiary), looks up firm policy citations (FINRA 2111, "
        "Cross-Border Wire policy, BSA), and recalls prior session history.\n"
        "- 👤 **You decide** — every finding is presented for your judgment: "
        "**Flag** for client follow-up, or **Dismiss** as no concern.\n"
        "- 🔍 **Every step is visible** — when investigation runs you will see "
        "each tool the AI calls in real time, and every finding includes its "
        "policy citation so it can be defended in a supervisory audit.\n"
        "- 📚 **Memory persists** — your decisions are recorded in the firm's "
        "long-term audit trail (left sidebar shows the live file)."
    )


# ============================================================================
# Client metadata (sidebar only -- chat is the primary surface)
# ============================================================================

clients = json.loads((DATA_DIR / "clients.json").read_text())
ltm_data = json.loads((DATA_DIR / "long_term_memory.json").read_text())


def _tier(cid: str) -> str:
    h = ltm_data.get(cid, {}).get("history", [])
    if not h:
        return "new client"
    if len(h) <= 2:
        return "few weeks of history"
    return "long-time client"


with st.sidebar:
    st.header("Available clients")
    for cid, c in clients.items():
        st.markdown(
            f"**{cid}** — {c['name']}\n\n"
            f"_{c['age']} y/o, {c['risk_profile']}, ${c['net_worth']:,.0f}, "
            f"{_tier(cid)}_"
        )
        st.divider()

    if st.button("↻ Reset chat"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    st.divider()
    # --- Live LTM viewer -- proves persistence to reviewer -----------------
    st.subheader("📚 Long-Term Memory (live)")
    st.caption(
        "Re-read from `data/long_term_memory.json` on every Streamlit run. "
        "This file is the audit trail; each completed session appends a "
        "compact entry here."
    )
    try:
        ltm_live = json.loads((DATA_DIR / "long_term_memory.json").read_text())
    except Exception:
        ltm_live = {}
    for cid in clients.keys():
        entry = ltm_live.get(cid, {})
        history = entry.get("history", [])
        with st.expander(
            f"{cid} — {len(history)} session(s) on record",
            expanded=False,
        ):
            if not history:
                st.write("_No prior sessions. This client is new to the system._")
            else:
                for i, h in enumerate(history, 1):
                    st.markdown(
                        f"**Session {i}** · `{h.get('timestamp', '')[:19]}` · "
                        f"risk: `{h.get('risk_level', '?')}` · "
                        f"flagged: {h.get('anomaly_count', 0)} / "
                        f"kept: {h.get('kept_count', 0)}"
                    )
                    st.caption(h.get("summary", "")[:200])

    st.divider()
    st.caption(
        "Type to the AI like you would a colleague.\n\n"
        "Examples:\n"
        "- _Analyze C001_\n"
        "- _Look at Sarah Johnson_\n"
        "- _keep_ / _dismiss_ (during review)\n"
        "- _Why is that flagged?_ (after report)\n"
        "- _new_ to switch clients"
    )


# ============================================================================
# Session state initialization
# ============================================================================

GREETING = (
    "Hi 👋 I'm your wealth-advisor AI assistant. You manage many clients, and "
    "I can't expect you to watch every transaction yourself. My job is to "
    "**pre-screen each client's recent activity** and surface anything you "
    "may want to discuss during your next conversation with them.\n\n"
    "For every item I surface, you decide: **Flag** it for client follow-up, "
    "or **Dismiss** as no concern. (The compliance team can also review the "
    "same audit trail later — same data, different lens.)\n\n"
    "Which client should we review today? "
    "**C001 (Alex Chen)**, **C002 (Sarah Johnson)**, or **C003 (Robert Williams)**?"
)


def _init_state() -> None:
    defaults = {
        "messages": [{"role": "assistant", "content": GREETING}],
        "chat_state": "idle",          # idle | reviewing | done
        "selected_client": None,
        "session_ctx": None,            # SessionContext (mutated across phases)
        "anomalies_queue": [],          # list[Anomaly] awaiting review
        "hitl_decisions": [],           # list[AnomalyDecision]
        "advisor_app": None,
        "llm_provider_name": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _get_app() -> WealthAdvisorApp:
    if st.session_state.advisor_app is None:
        llm = LLMTool(provider=get_default_provider())
        st.session_state.llm_provider_name = llm.provider_name
        st.session_state.advisor_app = WealthAdvisorApp(
            llm=llm,
            data_dir=DATA_DIR,
        )
    return st.session_state.advisor_app


# ============================================================================
# Intent parsing
# ============================================================================

def _parse_client(text: str) -> str | None:
    t = text.lower().strip()
    if "c001" in t or "alex" in t:
        return "C001"
    if "c002" in t or "sarah" in t:
        return "C002"
    if "c003" in t or "robert" in t:
        return "C003"
    return None


def _parse_decision(text: str) -> str | None:
    """Map user text to canonical {keep, dismiss}.

    Internal vocabulary stays as 'keep'/'dismiss' for audit consistency.
    UI surface uses the compliance-officer-natural words:
      'flag' / 'escalate' -> keep      (flag this for follow-up)
      'dismiss' / 'clear' -> dismiss   (mark as reviewed, no concern)
    Backwards-compat: old 'keep' input still accepted.
    """
    t = text.lower().strip()
    if t in ("flag", "f", "escalate", "e", "keep", "k", "yes", "y", "1", "✓"):
        return "keep"
    if t in ("dismiss", "d", "clear", "c", "no", "n", "0", "x", "skip"):
        return "dismiss"
    return None


# Map technical detector strings to plain-English compliance-officer labels.
_DETECTOR_LABELS = {
    "zscore_amount": "Unusual transaction amount",
    "iqr_per_category": "Unusual amount within this spending category",
    "rule:large_outflow": "Large outflow relative to net worth",
    "rule:off_hours": "Off-hours transaction (1–5 AM)",
    "rule:cross_border_high_value": "Cross-border wire above $10k KYC threshold",
    "rule:repeated_new_merchant": "Repeated transfers to a new beneficiary",
}

# Map detector string fragments to FirmPolicyTool topics so we can surface
# the policy citation in the UI even when the agent didn't store it on the
# anomaly itself.
_DETECTOR_TO_POLICY_TOPIC = {
    "rule:large_outflow": "large_outflow",
    "rule:off_hours": "off_hours_activity",
    "rule:cross_border_high_value": "cross_border_wire",
    "rule:repeated_new_merchant": "repeated_new_merchant",
}


def _policy_snippet_for(anomaly) -> str | None:
    """Best-effort policy citation for the most material rule on this anomaly."""
    from wealth_advisor.tools.policy import FirmPolicyTool
    tool = FirmPolicyTool()
    for det_key, topic in _DETECTOR_TO_POLICY_TOPIC.items():
        if det_key in anomaly.detector:
            result = tool.lookup(topic)
            if result.get("found"):
                return result["snippet"]
    return None


def _humanize_detector(detector: str) -> str:
    """Turn 'zscore_amount + rule:cross_border_high_value' into a human-readable
    headline a compliance officer can act on without a stats background."""
    parts = [p.strip() for p in detector.split("+")]
    labels = []
    for p in parts:
        labels.append(_DETECTOR_LABELS.get(p, p))
    # Deduplicate while preserving order
    seen = set()
    out = []
    for l in labels:
        if l not in seen:
            seen.add(l)
            out.append(l)
    return " · ".join(out)


_TOOL_LIVE_LABELS = {
    "calculate_zscore_outliers": "Running z-score on transaction amounts",
    "calculate_iqr_outliers": "Detecting within-category outliers (IQR)",
    "evaluate_rules": "Evaluating firm risk rules",
    "check_historical_context": "Checking prior session history",
    "lookup_firm_policy": "Looking up firm policy citation",
}


def _format_stream_line(event) -> str | None:
    """Translate a TraceEvent into a one-line bullet for the live status block.

    Returns None for events we choose not to surface (the bullet list stays
    focused on what the *advisor* cares about, not every internal turn).
    """
    e = event.event
    p = event.payload or {}

    if e == "agent.data_fetcher.start":
        return "- 📥 Fetching client profile, transactions, market context, and prior history…"
    if e == "agent.data_fetcher.complete":
        return f"- ✓ Data ingest complete ({event.duration_ms:.0f} ms)"
    if e == "agent.analyzer.start":
        return "- 🧠 AnalyzerAgent starting investigation (ReAct loop)…"
    if e.startswith("tool.") and e.endswith(".call"):
        tool_name = e.removeprefix("tool.").removesuffix(".call")
        label = _TOOL_LIVE_LABELS.get(tool_name, f"Running tool `{tool_name}`")
        args = p.get("arguments") or {}
        if tool_name == "lookup_firm_policy" and args.get("topic"):
            return f"- ⚡ {label}: `{args['topic']}`…"
        return f"- ⚡ {label}…"
    if e.startswith("tool.") and e.endswith(".complete"):
        tool_name = e.removeprefix("tool.").removesuffix(".complete")
        summary = p.get("result_summary", "done")
        return f"  ↳ ✓ {summary} ({event.duration_ms:.0f} ms)"
    if e == "agent.analyzer.reasoning":
        # Trim to one sentence so it stays readable in the stream.
        summary = (p.get("summary") or "").split(".")[0].strip()
        if summary:
            return f"- 💭 AnalyzerAgent: _{summary}._"
        return None
    if e == "agent.analyzer.complete":
        n = p.get("anomaly_count", 0)
        return f"- 🎯 Investigation complete: {n} potential anomaly/anomalies surfaced for your review."
    return None


_TOOL_CHIP_META = {
    "calculate_zscore_outliers": ("🔬", "z-score"),
    "calculate_iqr_outliers": ("📊", "IQR per category"),
    "evaluate_rules": ("⚖️", "firm risk rules"),
    "check_historical_context": ("🕒", "prior session history"),
    "lookup_firm_policy": ("📜", "firm policy"),
}


def _build_tool_chips(ctx) -> list[dict]:
    """Aggregate trace events into one chip per distinct tool the agent called.

    Each chip captures: count, total duration, last result_summary (the
    advisor-readable phrase produced by the analyzer), and the raw per-call
    arguments for the expandable detail panel.
    """
    by_tool: dict[str, dict] = {}
    for t in ctx.trace:
        if not t.event.startswith("tool."):
            continue
        if t.event.endswith(".call"):
            name = t.event.removeprefix("tool.").removesuffix(".call")
            entry = by_tool.setdefault(name, {
                "name": name,
                "calls": 0,
                "duration_ms": 0.0,
                "last_summary": "",
                "calls_detail": [],
            })
            entry["calls"] += 1
            entry["calls_detail"].append({
                "args": t.payload.get("arguments") or {},
                "turn": t.payload.get("turn"),
                "summary": None,
                "duration_ms": None,
            })
        elif t.event.endswith(".complete"):
            name = t.event.removeprefix("tool.").removesuffix(".complete")
            entry = by_tool.setdefault(name, {
                "name": name, "calls": 0, "duration_ms": 0.0,
                "last_summary": "", "calls_detail": [],
            })
            entry["duration_ms"] += t.duration_ms or 0.0
            summary = t.payload.get("result_summary", "")
            entry["last_summary"] = summary
            # Attach summary + duration to the most recent matching call entry
            for call in reversed(entry["calls_detail"]):
                if call["summary"] is None:
                    call["summary"] = summary
                    call["duration_ms"] = t.duration_ms
                    break
    return list(by_tool.values())


def _render_tool_chips(chips: list[dict]) -> None:
    """Render the chip badge row + expandable per-tool detail panel."""
    if not chips:
        st.caption(
            "_(Deterministic fallback path — no LLM-driven tool selection in this run.)_"
        )
        return

    # Badge row: emoji · label (×count, total ms)
    badges = []
    for c in chips:
        emoji, label = _TOOL_CHIP_META.get(c["name"], ("🔧", c["name"]))
        count_str = f"×{c['calls']}" if c["calls"] > 1 else "×1"
        badges.append(f"`{emoji} {label} {count_str} · {c['duration_ms']:.0f}ms`")
    st.markdown(" ".join(badges))

    # Detail panel
    with st.expander(
        f"🔍 What the AI investigated — {len(chips)} tools, "
        f"{sum(c['calls'] for c in chips)} total calls",
        expanded=False,
    ):
        for c in chips:
            emoji, label = _TOOL_CHIP_META.get(c["name"], ("🔧", c["name"]))
            st.markdown(
                f"**{emoji} {label}** — {c['calls']} call(s), "
                f"{c['duration_ms']:.0f} ms total"
            )
            if c["last_summary"]:
                st.markdown(f"&nbsp;&nbsp;↳ Result: _{c['last_summary']}_")
            for i, call in enumerate(c["calls_detail"], 1):
                args = call.get("args") or {}
                if args:
                    args_str = ", ".join(f"`{k}={v!r}`" for k, v in args.items())
                    st.caption(
                        f"&nbsp;&nbsp;&nbsp;&nbsp;Call {i}: args = {args_str}"
                    )
                if call.get("summary") and c["calls"] > 1:
                    st.caption(
                        f"&nbsp;&nbsp;&nbsp;&nbsp;Call {i}: → {call['summary']} "
                        f"({call.get('duration_ms', 0):.0f} ms)"
                    )
            st.divider()


def _is_reset(text: str) -> bool:
    return text.lower().strip() in (
        "new", "another", "start over", "reset", "switch", "switch client"
    )


# ============================================================================
# Message helpers
# ============================================================================

def _ai(content: str, **extra) -> None:
    st.session_state.messages.append({"role": "assistant", "content": content, **extra})


def _user(content: str) -> None:
    st.session_state.messages.append({"role": "user", "content": content})


# ============================================================================
# State handlers
# ============================================================================

def _handle_idle(user_text: str) -> None:
    cid = _parse_client(user_text)
    if not cid:
        _ai(
            "I didn't catch which client. Try **Analyze C001**, **Sarah**, or just "
            "**C003**. Available IDs are C001 / C002 / C003."
        )
        return

    st.session_state.selected_client = cid
    name = clients[cid]["name"]

    # Show a placeholder "analyzing" message; the actual run happens below
    _ai(
        f"Starting analysis for **{name}** ({cid}). Running data ingest, "
        f"then the AnalyzerAgent will investigate using its tools..."
    )

    app = _get_app()
    # Build a fresh SessionContext and run pre-HITL only
    from datetime import datetime
    ctx = SessionContext(
        session_id=f"s-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        client_id=cid,
        started_at=datetime.now(),
    )

    # --- Live investigation stream -----------------------------------------
    # Subscribe to TraceEvents in real time and surface them in an st.status
    # block. This is what makes the agentic behavior *visible*: the advisor
    # sees each tool the AI chooses to call as it happens, not after the fact.
    stream_log: list[str] = []
    try:
        with st.status(
            f"🔍 Investigating {name}…", expanded=True
        ) as status_box:
            stream_md = st.empty()

            def _on_event(event) -> None:
                line = _format_stream_line(event)
                if not line:
                    return
                stream_log.append(line)
                stream_md.markdown("\n".join(stream_log))
                # Update the header label with the most recent step so the
                # collapsed view (after expansion auto-closes) still tells
                # a story.
                short = line.lstrip("- ").split("(")[0].strip()
                status_box.update(label=f"🔍 Investigating {name} — {short}")

            ctx._on_trace_event = _on_event
            ctx = app.orchestrator.run_pre_hitl(ctx)
            ctx._on_trace_event = None  # release the closure
            status_box.update(
                label=f"✅ Investigation of {name} complete",
                state="complete",
                expanded=False,
            )
    except ClientNotFoundError as e:
        _ai(f"Couldn't fetch client data: {e}. Try a different client.")
        st.session_state.chat_state = "idle"
        return
    except Exception as e:  # noqa: BLE001
        _ai(f"Unexpected error during analysis: {e}")
        st.session_state.chat_state = "idle"
        return

    st.session_state.session_ctx = ctx

    # Build a chip payload from the trace so we can render visible "show the
    # work" badges on the investigation-complete chat bubble. This is what
    # converts an opaque chatbot turn into a defensible agentic audit surface.
    n = len(ctx.anomalies)
    chips = _build_tool_chips(ctx)
    hist_note = (
        f" Past sessions on record: {ctx.historical_summary.past_anomaly_count} prior anomalies."
        if ctx.historical_summary else " No prior history."
    )

    _ai(
        f"✅ Investigation complete.{hist_note}\n\n"
        f"**Found {n} potential anomalies.** "
        + ("Let me walk you through each one." if n > 0 else "No material concerns to review."),
        tool_chips=chips,
    )

    if n == 0:
        _finalize()
        return

    st.session_state.anomalies_queue = list(ctx.anomalies)
    st.session_state.hitl_decisions = []
    st.session_state.chat_state = "reviewing"
    _ask_next_anomaly()


def _handle_reviewing(user_text: str) -> None:
    decision = _parse_decision(user_text)
    if decision is None:
        # Intent routing: treat the input as a free-form question about the
        # current item or session. Answer via LLM with session context, then
        # re-ask for the decision. This is the supervised-AI UX pattern:
        # the compliance officer can probe the agent before deciding.
        ctx = st.session_state.session_ctx
        current = (
            st.session_state.anomalies_queue[0]
            if st.session_state.anomalies_queue else None
        )
        llm = LLMTool(provider=get_default_provider())
        st.session_state.llm_provider_name = llm.provider_name
        history_simple = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
            if "content" in m and not m.get("type")
        ]
        focus = ""
        if current is not None:
            focus = (
                f"\n\nContext: the compliance officer is currently reviewing "
                f"item {current.detector} (severity {current.severity.value}, "
                f"score {current.score:.2f}, transaction {current.transaction_id}). "
                f"They have not yet decided keep or dismiss."
            )
        answer = llm.answer_question(ctx, user_text + focus, history_simple)
        _ai(answer + f"\n\n_— answered by `{llm.provider_name}` provider_")
        # NOTE: deliberately no robotic "back to the review" re-prompt here.
        # The compliance officer already saw "Item N/M — keep or dismiss?".
        # Trust them to type the decision when ready. Repetitive prompts feel
        # like a form, not a conversation.
        return

    current = st.session_state.anomalies_queue.pop(0)
    st.session_state.hitl_decisions.append(AnomalyDecision(
        anomaly_id=current.id,
        decision=decision,
        reviewer="streamlit",
    ))

    if user_text.lower().strip() == "skip" and st.session_state.anomalies_queue:
        # dismiss all remaining
        for a in st.session_state.anomalies_queue:
            st.session_state.hitl_decisions.append(AnomalyDecision(
                anomaly_id=a.id, decision="dismiss", reviewer="streamlit", note="bulk skip",
            ))
        st.session_state.anomalies_queue = []

    decision_word = {"keep": "Flagged", "dismiss": "Dismissed"}[decision]
    _ai(
        f"_{decision_word}._"
        + ("" if st.session_state.anomalies_queue else " All items reviewed.")
    )

    if st.session_state.anomalies_queue:
        _ask_next_anomaly()
    else:
        _finalize()


def _handle_done(user_text: str) -> None:
    if _is_reset(user_text):
        # Reset everything but keep state container around
        keep_provider = st.session_state.llm_provider_name
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        _init_state()
        st.session_state.llm_provider_name = keep_provider
        return

    ctx = st.session_state.session_ctx
    if ctx is None:
        _ai("(No active session. Type a client ID to start.)")
        st.session_state.chat_state = "idle"
        return

    llm = LLMTool(provider=get_default_provider())
    st.session_state.llm_provider_name = llm.provider_name
    history_simple = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if "content" in m and not m.get("type")
    ]
    answer = llm.answer_question(ctx, user_text, history_simple)
    _ai(answer + f"\n\n_— answered by `{llm.provider_name}` provider_")


def _ask_next_anomaly() -> None:
    queue = st.session_state.anomalies_queue
    if not queue:
        return
    a = queue[0]
    total = len(st.session_state.session_ctx.anomalies)
    current = total - len(queue) + 1
    sev_emoji = {"low": "🟢", "medium": "🟡", "high": "🔴"}[a.severity.value]
    sev_word = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}[a.severity.value]
    headline = _humanize_detector(a.detector)

    # Look up the transaction so we can show $ amount and merchant in plain English
    txn_meta = ""
    ctx = st.session_state.session_ctx
    if ctx and ctx.transactions:
        txn = next((t for t in ctx.transactions if t.id == a.transaction_id), None)
        if txn is not None:
            sign = "outflow" if txn.amount < 0 else "inflow"
            txn_meta = (
                f"\n\n**Transaction**: `{txn.id}` · "
                f"${abs(txn.amount):,.2f} {sign} to **{txn.merchant}** "
                f"({txn.country}) · {txn.category} · "
                f"{txn.timestamp.strftime('%b %d, %Y')}"
            )

    # Surface a firm policy citation if any of the anomaly's rules has one.
    policy_snippet = _policy_snippet_for(a)
    policy_line = f"\n\n📜 **Cited policy**: {policy_snippet}" if policy_snippet else ""

    _ai(
        f"**Item {current} of {total}** — {sev_emoji} **{sev_word} priority** · {headline}"
        f"{txn_meta}\n\n"
        f"**Why I'm surfacing this**: {a.explanation}"
        f"{policy_line}\n\n"
        "Do you want to **Flag** this to discuss with the client at your next "
        "touchpoint, or **Dismiss** as nothing to follow up on? _(You can also "
        "ask me a question about it first; type **skip** to dismiss the rest in "
        "bulk.)_"
    )


def _finalize() -> None:
    """Apply HITL decisions, run post-HITL (insight + persist), show report."""
    app = _get_app()
    ctx = st.session_state.session_ctx
    decisions = st.session_state.hitl_decisions

    # Snapshot LTM size for the active client BEFORE persisting -- so we can
    # show the reviewer that this session caused an actual write.
    try:
        ltm_before = json.loads(
            (DATA_DIR / "long_term_memory.json").read_text()
        )
        before_count = len(ltm_before.get(ctx.client_id, {}).get("history", []))
    except Exception:
        before_count = 0

    if decisions:
        ctx = app.orchestrator.apply_hitl_decisions(ctx, decisions)
    ctx = app.orchestrator.run_post_hitl(ctx)
    st.session_state.session_ctx = ctx

    # Snapshot LTM size AFTER persisting
    try:
        ltm_after = json.loads(
            (DATA_DIR / "long_term_memory.json").read_text()
        )
        after_count = len(ltm_after.get(ctx.client_id, {}).get("history", []))
    except Exception:
        after_count = before_count

    if after_count > before_count:
        _ai(
            f"📚 **Long-term memory updated.** This session was appended to "
            f"`data/long_term_memory.json` for client `{ctx.client_id}`. "
            f"Sessions on record for this client: **{before_count} → "
            f"{after_count}**. (See the LTM expander in the sidebar to verify.)"
        )

    # Inline summary message
    if ctx.report:
        risk_emoji = {"low": "🟢", "medium": "🟡", "high": "🔴"}[ctx.report.overall_risk_level.value]
        kept = len([d for d in decisions if d.decision == "keep"])
        dismissed = len([d for d in decisions if d.decision == "dismiss"])
        decision_note = (
            f" You kept {kept}, dismissed {dismissed}." if decisions else ""
        )
        _ai(
            f"✍️ Advisory report drafted.{decision_note}",
            type="report",
            ctx_snapshot=ctx,  # for the renderer
        )

    _ai(
        "Anything else? You can ask a follow-up question about this client "
        "(e.g. _why was that flagged?_), or type **new** to switch clients."
    )
    st.session_state.chat_state = "done"


# ============================================================================
# Renderer for the rich report message
# ============================================================================

def _render_report_card(ctx) -> None:
    if ctx is None or ctx.report is None:
        return
    r = ctx.report
    risk_emoji = {"low": "🟢", "medium": "🟡", "high": "🔴"}[r.overall_risk_level.value]
    cols = st.columns(3)
    cols[0].metric("Risk", f"{risk_emoji} {r.overall_risk_level.value.upper()}")
    cols[1].metric("Confidence", f"{r.confidence_score:.2f}")
    cols[2].metric("Uses history", "yes" if r.references_historical else "no")

    st.markdown("**Executive Summary**")
    st.write(r.executive_summary)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Top Concerns**")
        if r.top_concerns:
            for c in r.top_concerns:
                st.markdown(f"- {c}")
        else:
            st.caption("No material concerns.")
    with c2:
        st.markdown("**Recommended Actions**")
        for a in r.recommended_actions:
            st.markdown(f"- {a}")

    with st.expander("Execution trace"):
        for t in ctx.trace:
            dur = f" ({t.duration_ms:.0f}ms)" if t.duration_ms else ""
            st.code(f"{t.agent:>14}  {t.event}{dur}", language="text")

    with st.expander("Raw JSON output"):
        st.code(
            json.dumps(ctx.model_dump(mode="json"), indent=2, default=str),
            language="json",
        )


# ============================================================================
# Main: render history + accept input
# ============================================================================

# Show provider chip with diagnostic. The provider chosen at app-init time is
# cached in advisor_app; per-Q&A providers are re-resolved each turn (so a key
# set after Streamlit started will be picked up by Q&A but NOT by the cached
# AnalyzerAgent). Click "Reset chat" to fully re-init.
import os as _os
_env_groq = "set" if _os.getenv("GROQ_API_KEY") else "not set"
provider = st.session_state.llm_provider_name or "(initializing)"
st.caption(
    f"LLM provider in use: `{provider}` · GROQ_API_KEY env: `{_env_groq}` · "
    "If you just set the key, click **Reset chat** in the sidebar to re-init the agent."
)

# Render all prior messages
for msg in st.session_state.messages:
    avatar = "🧠" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("tool_chips") is not None:
            _render_tool_chips(msg["tool_chips"])
        if msg.get("type") == "report":
            _render_report_card(msg.get("ctx_snapshot"))


# Chat input
prompt = st.chat_input("Type to your AI assistant…")
if prompt:
    _user(prompt)
    state = st.session_state.chat_state
    try:
        if state == "idle":
            _handle_idle(prompt)
        elif state == "reviewing":
            _handle_reviewing(prompt)
        elif state == "done":
            _handle_done(prompt)
    except HITLPendingException:
        # Pause signal -- the orchestrator wants to defer to the human. This
        # is not an error; it must propagate so the calling layer (Streamlit
        # state machine) can swap into the reviewing state. The chatbot
        # currently uses the split-resume orchestrator API directly, so this
        # raise is defensive against a future caller that might wire
        # StreamlitReviewer into orchestrator.run() instead.
        raise
    except Exception as e:  # noqa: BLE001 — never crash the chatbot
        _ai(f"_(Internal error: {e}. Type **reset** in the sidebar to start over.)_")
    st.rerun()
