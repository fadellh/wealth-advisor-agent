"""AnalyzerAgent -- LLM-driven anomaly investigator using a ReAct-style loop.

This is the agent that exercises real **agency**:

  * It is given a system role, the client context, and a list of investigation
    tools (z-score, IQR, rules, historical comparison).
  * The LLM decides which tools to call, in what order, with what arguments.
  * After each tool call we feed the result back, and the loop continues until
    the LLM produces a final natural-language summary (or we hit the safety
    iteration cap).
  * Raw tool outputs are then deterministically structured into Anomaly objects.
    The LLM's job is to investigate; the tooling's job is to produce signals.

If no LLM is configured (`llm=None`), the agent transparently falls back to a
deterministic investigation pipeline that runs every tool. This keeps the
system testable without any external dependencies.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime

from wealth_advisor.errors import LLMError
from wealth_advisor.models import Anomaly, SessionContext, Severity, TraceEvent, emit_trace
from wealth_advisor.tools.interfaces import (
    PolicyProtocol, RulesProtocol, StatsProtocol,
)
from wealth_advisor.tools.llm import ChatMessage, LLMProvider, ToolCall

log = logging.getLogger(__name__)


# Cap turns of the ReAct loop to bound cost and prevent runaway agents.
MAX_REACT_TURNS = 8

ANALYZER_SYSTEM_PROMPT = """You are an AI compliance investigator working alongside a compliance officer at a wealth management firm. Your job is to investigate a client's recent activity and surface regulatory risk signals for supervisory review.

You operate under a "supervised AI" model: every finding you produce will be reviewed by a human compliance officer before it becomes part of the firm's record. You should investigate thoroughly but stop once you have enough signal to summarize.

You have access to tools. A typical investigation:
1. Run statistical detection (z-score) on transaction amounts to find numeric outliers.
2. Run category-aware IQR detection to catch within-category outliers (a $650 dinner when most dinners are $80).
3. Evaluate firm risk rules (large outflows vs net worth, off-hours activity, cross-border high-value, repeated transfers to new beneficiaries).
4. For any signal that triggers a rule, look up the corresponding firm policy / regulatory rule (e.g. "cross_border_wire", "suitability") so the compliance officer sees the policy citation.
5. If the client has prior session history, check whether the new patterns are continuations of previously reviewed behavior (legitimate) or genuinely new.
6. Summarize the most material findings in 2-3 sentences for the compliance officer's review.

Be efficient: do not call the same tool twice with the same arguments. Stop investigating once you have enough."""


# OpenAI/Groq-compatible function schemas
ANALYZER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_zscore_outliers",
            "description": (
                "Compute z-score outliers across the client's transactions for a "
                "numeric field. Returns the list of outliers with their z-scores."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {
                        "type": "string",
                        "enum": ["amount"],
                        "description": "Transaction field to compute z-score on.",
                    },
                    "threshold": {
                        "type": "number",
                        "description": "Absolute z-score threshold (default 2.0).",
                    },
                },
                "required": ["field"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_iqr_outliers",
            "description": (
                "Detect amount outliers within each category using inter-quartile "
                "range. Catches anomalies that global z-score misses (e.g. a $650 "
                "restaurant bill when most restaurant bills are $80)."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_rules",
            "description": (
                "Evaluate domain risk rules: large outflow (>10% net worth), "
                "off-hours (1-5 AM), cross-border high-value (>$10k cross-border), "
                "repeated new merchant (same merchant 3+ times)."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_historical_context",
            "description": (
                "Return a short summary of the client's prior session history "
                "(if any) so you can judge whether current patterns are new or "
                "continuations. Returns 'no_history' if the client is new."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_firm_policy",
            "description": (
                "Look up the firm policy / regulatory rule snippet relevant "
                "to a topic. Use this to ground a finding in a specific cited "
                "policy that the compliance officer will recognize. Topics: "
                "cross_border_wire, large_outflow, off_hours_activity, "
                "repeated_new_merchant, suitability, books_and_records. "
                "Natural language also works: 'wire', 'kyc', 'new merchant'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "The policy topic to look up.",
                    },
                },
                "required": ["topic"],
            },
        },
    },
]


class AnalyzerAgent:
    name = "analyzer"

    def __init__(
        self,
        stats: StatsProtocol,
        rules_engine: RulesProtocol,
        llm: LLMProvider | None = None,
        policy: PolicyProtocol | None = None,
    ) -> None:
        self.stats = stats
        self.rules = rules_engine
        self.llm = llm
        # Lazy import to keep the dependency optional and avoid circular refs.
        if policy is None:
            from wealth_advisor.tools.policy import FirmPolicyTool
            policy = FirmPolicyTool()
        self.policy = policy

    # === Public ===================================================

    def run(self, ctx: SessionContext) -> SessionContext:
        t0 = time.perf_counter()
        emit_trace(ctx, TraceEvent(
            timestamp=datetime.now(), agent=self.name, event="agent.analyzer.start"
        ))

        if self.llm is None:
            ctx = self._run_deterministic(ctx)
        else:
            try:
                ctx = self._run_react(ctx)
            except LLMError as e:
                log.warning("analyzer.react_failed", extra={"error": str(e)})
                ctx.warnings.append(f"analyzer_llm_fallback: {e}")
                ctx = self._run_deterministic(ctx)

        emit_trace(ctx, TraceEvent(
            timestamp=datetime.now(),
            agent=self.name,
            event="agent.analyzer.complete",
            duration_ms=(time.perf_counter() - t0) * 1000,
            payload={"anomaly_count": len(ctx.anomalies)},
        ))
        return ctx

    # === LLM-driven ReAct path ===================================

    def _run_react(self, ctx: SessionContext) -> SessionContext:
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=ANALYZER_SYSTEM_PROMPT),
            ChatMessage(role="user", content=self._user_briefing(ctx)),
        ]

        z_outliers: list[dict] = []
        iqr_outliers: list[dict] = []
        rule_hits: list = []
        historical_text = "no_history"
        investigation_summary = ""

        for turn in range(MAX_REACT_TURNS):
            resp = self.llm.chat(messages=messages, tools=ANALYZER_TOOLS)
            messages.append(resp)

            # Stop condition: LLM returned final content with no tool calls
            if not resp.tool_calls:
                investigation_summary = (resp.content or "").strip()
                break

            for tc in resp.tool_calls:
                tool_t0 = time.perf_counter()
                emit_trace(ctx, TraceEvent(
                    timestamp=datetime.now(),
                    agent=self.name,
                    event=f"tool.{tc.name}.call",
                    payload={"arguments": tc.arguments, "turn": turn},
                ))

                result = self._execute_tool(tc, ctx)

                # Stash raw signals for downstream Anomaly composition
                if tc.name == "calculate_zscore_outliers":
                    z_outliers = result
                elif tc.name == "calculate_iqr_outliers":
                    iqr_outliers = result
                elif tc.name == "evaluate_rules":
                    rule_hits = result
                elif tc.name == "check_historical_context":
                    historical_text = result if isinstance(result, str) else json.dumps(result)

                emit_trace(ctx, TraceEvent(
                    timestamp=datetime.now(),
                    agent=self.name,
                    event=f"tool.{tc.name}.complete",
                    duration_ms=(time.perf_counter() - tool_t0) * 1000,
                    payload={
                        "arguments": tc.arguments,
                        "turn": turn,
                        "result_summary": _summarize_tool_result(tc.name, result),
                        "result": result,
                    },
                ))

                # Feed result back to LLM
                messages.append(ChatMessage(
                    role="tool",
                    tool_call_id=tc.id,
                    name=tc.name,
                    content=_truncate_for_llm(result),
                ))
        else:
            # Loop exited via for/else: max turns reached
            log.warning("analyzer.max_turns_reached", extra={"session_id": ctx.session_id})
            ctx.warnings.append("analyzer_max_turns_reached")

        # Compose Anomaly objects from raw signals (deterministic post-step)
        ctx.anomalies = self._compose_anomalies(z_outliers, iqr_outliers, rule_hits)

        # Record the agent's natural-language reasoning summary in trace
        if investigation_summary:
            emit_trace(ctx, TraceEvent(
                timestamp=datetime.now(),
                agent=self.name,
                event="agent.analyzer.reasoning",
                payload={"summary": investigation_summary[:500]},
            ))

        return ctx

    def _user_briefing(self, ctx: SessionContext) -> str:
        profile = ctx.client_profile
        txns = ctx.transactions
        category_breakdown = {}
        for t in txns:
            category_breakdown[t.category] = category_breakdown.get(t.category, 0) + 1
        cat_str = ", ".join(f"{k}({v})" for k, v in sorted(category_breakdown.items()))

        history_hint = (
            "Client has prior session history. Use check_historical_context to review."
            if ctx.historical_summary is not None
            else "Client has NO prior session history (new or first review)."
        )

        return (
            f"Investigate client {profile.name} ({profile.age} y/o, "
            f"{profile.risk_profile} risk profile, net worth ${profile.net_worth:,.0f}, "
            f"country {profile.country}).\n\n"
            f"There are {len(txns)} transactions in this batch. "
            f"Category breakdown: {cat_str}.\n\n"
            f"{history_hint}\n\n"
            "Use your tools to investigate. Stop and summarize when you have "
            "enough signal for human review."
        )

    def _execute_tool(self, tc: ToolCall, ctx: SessionContext):
        if tc.name == "calculate_zscore_outliers":
            field = tc.arguments.get("field", "amount")
            threshold = float(tc.arguments.get("threshold", 2.0))
            return self.stats.zscore_outliers(ctx.transactions, field=field, threshold=threshold)
        if tc.name == "calculate_iqr_outliers":
            return self.stats.iqr_outliers_per_category(ctx.transactions)
        if tc.name == "evaluate_rules":
            return [
                {
                    "rule": hit.rule,
                    "transaction_id": hit.transaction_id,
                    "severity": hit.severity.value,
                    "detail": hit.detail,
                }
                for hit in self.rules.evaluate(ctx.transactions, ctx.client_profile)
            ]
        if tc.name == "check_historical_context":
            if ctx.historical_summary is None:
                return "no_history"
            h = ctx.historical_summary
            return {
                "past_anomaly_count": h.past_anomaly_count,
                "past_risk_trend": [s.value for s in h.past_risk_trend],
                "summary": h.summary_text[:400],
            }
        if tc.name == "lookup_firm_policy":
            topic = tc.arguments.get("topic", "")
            return self.policy.lookup(topic)
        return {"error": f"unknown tool: {tc.name}"}

    # === Deterministic fallback path =============================

    def _run_deterministic(self, ctx: SessionContext) -> SessionContext:
        z_outliers = self.stats.zscore_outliers(ctx.transactions, field="amount", threshold=2.0)
        iqr_outliers = self.stats.iqr_outliers_per_category(ctx.transactions)
        rule_hits = [
            {
                "rule": h.rule,
                "transaction_id": h.transaction_id,
                "severity": h.severity.value,
                "detail": h.detail,
            }
            for h in self.rules.evaluate(ctx.transactions, ctx.client_profile)
        ]
        ctx.anomalies = self._compose_anomalies(z_outliers, iqr_outliers, rule_hits)
        return ctx

    # === Shared: raw signals -> Anomaly objects ==================

    def _compose_anomalies(
        self,
        z_outliers: list[dict],
        iqr_outliers: list[dict],
        rule_hits: list[dict],
    ) -> list[Anomaly]:
        anomalies: dict[str, Anomaly] = {}

        for z in z_outliers:
            tid = z["transaction_id"]
            a_id = _deterministic_id(tid)
            anomalies[tid] = Anomaly(
                id=a_id,
                transaction_id=tid,
                type="statistical", detector="zscore_amount",
                score=min(abs(z["zscore"]) / 5.0, 1.0),
                severity=Severity.HIGH if abs(z["zscore"]) > 3 else Severity.MEDIUM,
                explanation=(
                    f"Transaction amount is {abs(z['zscore']):.1f} standard "
                    f"deviations from the client's typical spending pattern."
                ),
                raw_signal=z,
            )

        for i in iqr_outliers:
            tid = i["transaction_id"]
            if tid in anomalies:
                anomalies[tid].type = "hybrid"
                anomalies[tid].detector += " + iqr_per_category"
                anomalies[tid].raw_signal.update({"iqr": i})
            else:
                a_id = _deterministic_id(tid)
                anomalies[tid] = Anomaly(
                    id=a_id, transaction_id=tid,
                    type="statistical", detector="iqr_per_category",
                    score=0.5, severity=Severity.MEDIUM,
                    explanation=(
                        f"Transaction is an outlier within its category "
                        f"({i.get('category', '?')}): value ${abs(i['value']):.2f} "
                        f"vs expected range."
                    ),
                    raw_signal=i,
                )

        for hit in rule_hits:
            tid = hit["transaction_id"]
            sev = Severity(hit["severity"])
            if tid in anomalies:
                anomalies[tid].type = "hybrid"
                anomalies[tid].detector += f" + rule:{hit['rule']}"
                anomalies[tid].severity = max(
                    anomalies[tid].severity, sev, key=_sev_rank
                )
                anomalies[tid].raw_signal.update({hit["rule"]: hit["detail"]})
            else:
                a_id = _deterministic_id(tid)
                anomalies[tid] = Anomaly(
                    id=a_id, transaction_id=tid,
                    type="rule", detector=f"rule:{hit['rule']}",
                    score=_sev_score(sev), severity=sev,
                    explanation=_rule_explanation(hit["rule"], hit["detail"]),
                    raw_signal={hit["rule"]: hit["detail"]},
                )

        return sorted(
            anomalies.values(),
            key=lambda a: (_sev_rank(a.severity), a.score),
            reverse=True,
        )


# === Helpers =====================================================

_SEV_ORDER = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}


def _sev_rank(s: Severity) -> int:
    return _SEV_ORDER[s]


def _sev_score(s: Severity) -> float:
    return {Severity.LOW: 0.3, Severity.MEDIUM: 0.6, Severity.HIGH: 0.9}[s]


def _rule_explanation(rule: str, detail: dict) -> str:
    if rule == "large_outflow":
        pct = detail.get("pct_net_worth", 0)
        return (
            f"Outflow of ${abs(detail.get('amount', 0)):,.0f} represents "
            f"{pct*100:.1f}% of net worth -- significant for the client's profile."
        )
    if rule == "off_hours":
        return (
            f"Transaction occurred at {detail.get('hour', '?')}:00 -- unusual "
            f"timing that may warrant verification."
        )
    if rule == "cross_border_high_value":
        return (
            f"Cross-border transaction (${abs(detail.get('amount', 0)):,.0f}) to "
            f"{detail.get('country', '?')}, above the $10k KYC scrutiny threshold."
        )
    if rule == "repeated_new_merchant":
        return (
            f"Merchant '{detail.get('merchant', '?')}' appears "
            f"{detail.get('occurrences', '?')} times in this batch -- check whether "
            f"this is an expected new recurring relationship."
        )
    return f"Rule '{rule}' triggered: {detail}"


def _deterministic_id(transaction_id: str) -> str:
    """Stable Anomaly.id derived from transaction_id.

    Important: we re-run the orchestrator across HITL pause/resume in the
    Streamlit UI, so anomaly IDs MUST be deterministic across runs. Otherwise
    the keep/dismiss decisions captured before the pause can't be matched
    against the anomalies surfaced after the pause.
    """
    base = transaction_id.removeprefix("txn-")
    return f"a-{base}"


def _truncate_for_llm(result, cap: int = 2000) -> str:
    s = json.dumps(result, default=str)
    if len(s) <= cap:
        return s
    return s[:cap] + "...(truncated)"


def _summarize_tool_result(name: str, result) -> str:
    """One-line, advisor-readable summary for the live investigation stream."""
    if name == "calculate_zscore_outliers":
        n = len(result) if isinstance(result, list) else 0
        return f"found {n} statistical outlier{'s' if n != 1 else ''}"
    if name == "calculate_iqr_outliers":
        n = len(result) if isinstance(result, list) else 0
        return f"found {n} within-category outlier{'s' if n != 1 else ''}"
    if name == "evaluate_rules":
        n = len(result) if isinstance(result, list) else 0
        if n == 0:
            return "no risk rules triggered"
        rules = sorted({hit.get("rule", "?") for hit in result}) if isinstance(result, list) else []
        return f"{n} rule hit{'s' if n != 1 else ''} ({', '.join(rules)})"
    if name == "check_historical_context":
        if result == "no_history" or result is None:
            return "no prior session history"
        return "found prior session history"
    if name == "lookup_firm_policy":
        if isinstance(result, dict):
            if not result.get("found"):
                return f"no policy matched topic '{result.get('topic', '?')}'"
            # Pull the citation prefix out of the snippet itself, e.g.
            # "Firm Policy 4.2 (Cross-Border Wires)" or "FINRA Rule 2111".
            snippet = result.get("snippet", "")
            head = snippet.split(":", 1)[0].strip() if ":" in snippet else result.get("topic", "policy")
            return f"matched {head}"
        return "policy matched"
    return "done"
