"""LLM tool -- provider abstraction with function-calling support.

Supports two LLM interaction patterns:

1. `complete(prompt)`        -- single-shot completion (used by InsightAgent for
                                structured-JSON synthesis).
2. `chat_with_tools(...)`    -- multi-turn chat with function calling. Used by
                                AnalyzerAgent for a true ReAct-style investigation
                                loop.

Both patterns have a Mock implementation, so the system runs end-to-end with
no API keys. The Mock for `chat_with_tools` follows a plausible deterministic
investigation script so reviewers can SEE the agent's reasoning path even
offline.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol

from wealth_advisor.errors import LLMError
from wealth_advisor.models import AdvisoryReport, Anomaly, Client, SessionContext, Severity

log = logging.getLogger(__name__)


# === Chat / tool-calling data shapes =============================

@dataclass
class ToolCall:
    """A tool invocation requested by the LLM."""
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatMessage:
    """A single turn in a tool-calling conversation."""
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] | None = None  # set on assistant turns that call tools
    tool_call_id: str | None = None           # set on `role=tool` results
    name: str | None = None                   # tool name on `role=tool` results


# === Provider Protocol ===========================================

class LLMProvider(Protocol):
    name: str

    def complete(self, prompt: str, **kwargs) -> str: ...

    def chat_with_tools(
        self,
        messages: list[ChatMessage],
        tools: list[dict],
        **kwargs,
    ) -> ChatMessage:
        """Return either an assistant message with `tool_calls` set,
        or an assistant message with final `content`."""
        ...


# === Mock provider (deterministic, no API key) ===================

class MockProvider:
    """Templated, deterministic. The default fallback.

    For `chat_with_tools`, the Mock follows a hardcoded investigation script
    that mirrors what a real LLM agent would plausibly do for the Analyzer
    role: run statistical detection, then run rules, then finalize.
    """
    name = "mock"

    def complete(self, prompt: str, **kwargs) -> str:
        # Follow-up Q&A path (chatbot). Match both "advisor's question:" (old)
        # and "officer's question:" (new compliance-aligned vocabulary).
        plower = prompt.lower()
        if "officer's question:" in plower or "advisor's question:" in plower:
            # Distinguish "asking for a data mutation" from "asking for info"
            if any(
                kw in plower
                for kw in ("correct", "update", "change", "fix", "set", "modify")
            ):
                return (
                    "Noted. I can answer questions about this session, but I "
                    "cannot modify the underlying client record from here -- "
                    "in production that would route to the CRM team for "
                    "supervisor-approved update. (Templated mock response -- "
                    "set GROQ_API_KEY for genuine reasoning.)"
                )
            return (
                "Based on the session findings, the most material risk is the "
                "set of cross-border and high-value items flagged earlier. "
                "I'd recommend confirming context with the client directly. "
                "(Templated mock response -- set GROQ_API_KEY for genuine "
                "reasoning.)"
            )
        # Synthesis path (InsightAgent)
        if (
            "advisory report" in prompt.lower()
            or "return only valid json" in prompt.lower()
        ):
            return json.dumps({
                "executive_summary": (
                    "Material risks identified in recent transactions warrant "
                    "client follow-up. Pattern suggests potential lifestyle change "
                    "or unfamiliar activity. Direct confirmation recommended."
                ),
                "top_concerns": [
                    "Large outbound transfer relative to net worth",
                    "Repeated transfers to unfamiliar merchant",
                    "Off-hours transaction timing",
                ],
                "recommended_actions": [
                    "Schedule a call with the client this week to confirm context",
                    "Review whether transfers reflect a planned lifestyle change",
                    "Re-evaluate risk profile if pattern persists",
                ],
                "overall_risk_level": "medium",
                "confidence_score": 0.65,
            })
        # Single-shot explain path (legacy bounded path; AnalyzerAgent now uses
        # chat_with_tools instead, but kept for back-compat).
        return (
            "This transaction stands out against the client's typical pattern. "
            "Given the client's risk profile, it merits closer review."
        )

    def chat_with_tools(
        self,
        messages: list[ChatMessage],
        tools: list[dict],
        **kwargs,
    ) -> ChatMessage:
        """
        Deterministic agent script for the Analyzer use case:

          Turn 1: assistant -> tool_call(calculate_zscore_outliers)
          Turn 2: assistant -> tool_call(calculate_iqr_outliers)
          Turn 3: assistant -> tool_call(evaluate_rules)
          Turn 4: assistant -> tool_call(check_historical_context)
          Turn 5: assistant -> final summary (no tool_calls)

        We figure out the current turn by counting prior assistant turns.
        """
        prior_assistant_turns = sum(1 for m in messages if m.role == "assistant")
        available_tool_names = [t["function"]["name"] for t in tools]

        # Script: tool_name in order, then None for final
        script_order = [
            "calculate_zscore_outliers",
            "calculate_iqr_outliers",
            "evaluate_rules",
            "check_historical_context",
            "lookup_firm_policy",  # cite policy for any rules that fired
            None,  # final answer
        ]
        # Filter to tools that exist on this agent
        usable = [n for n in script_order if n is None or n in available_tool_names]

        if prior_assistant_turns < len(usable) - 1:
            next_tool = usable[prior_assistant_turns]
            args = self._mock_args(next_tool)
            return ChatMessage(
                role="assistant",
                tool_calls=[ToolCall(
                    id=f"call_{uuid.uuid4().hex[:8]}",
                    name=next_tool,
                    arguments=args,
                )],
            )

        # Final answer: summarize what was discovered.
        summary = (
            "Investigation complete. Found multiple anomaly signals across "
            "statistical methods (z-score, IQR per category) and rule-based "
            "checks. Cross-referenced with the client's historical context "
            "where available. Top concerns surfaced for human review."
        )
        return ChatMessage(role="assistant", content=summary)

    @staticmethod
    def _mock_args(tool_name: str) -> dict:
        if tool_name == "calculate_zscore_outliers":
            return {"field": "amount", "threshold": 2.0}
        if tool_name == "calculate_iqr_outliers":
            return {}
        if tool_name == "evaluate_rules":
            return {}
        if tool_name == "check_historical_context":
            return {}
        if tool_name == "lookup_firm_policy":
            return {"topic": "cross_border_wire"}
        return {}


# === Groq provider (real function calling) =======================

class GroqProvider:
    name = "groq"

    def __init__(self, model: str = "llama-3.3-70b-versatile") -> None:
        try:
            from groq import Groq  # type: ignore
        except ImportError as e:
            raise LLMError(
                "groq package not installed. `pip install groq` or use Mock."
            ) from e
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise LLMError("GROQ_API_KEY not set")
        self.client = Groq(api_key=api_key)
        self.model = model

    def complete(self, prompt: str, **kwargs) -> str:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", 0.2),
                max_tokens=kwargs.get("max_tokens", 700),
            )
            return resp.choices[0].message.content or ""
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"groq.complete failed: {e}") from e

    def chat_with_tools(
        self,
        messages: list[ChatMessage],
        tools: list[dict],
        **kwargs,
    ) -> ChatMessage:
        wire = [self._serialize_message(m) for m in messages]
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=wire,
                tools=tools,
                tool_choice=kwargs.get("tool_choice", "auto"),
                temperature=kwargs.get("temperature", 0.2),
                max_tokens=kwargs.get("max_tokens", 800),
            )
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"groq.chat_with_tools failed: {e}") from e

        choice = resp.choices[0].message
        if choice.tool_calls:
            return ChatMessage(
                role="assistant",
                content=choice.content,
                tool_calls=[
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=json.loads(tc.function.arguments or "{}"),
                    )
                    for tc in choice.tool_calls
                ],
            )
        return ChatMessage(role="assistant", content=choice.content or "")

    @staticmethod
    def _serialize_message(m: ChatMessage) -> dict:
        if m.role == "tool":
            return {
                "role": "tool",
                "tool_call_id": m.tool_call_id,
                "name": m.name,
                "content": m.content or "",
            }
        if m.role == "assistant" and m.tool_calls:
            return {
                "role": "assistant",
                "content": m.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in m.tool_calls
                ],
            }
        return {"role": m.role, "content": m.content or ""}


# === Provider chooser ============================================

def get_default_provider() -> LLMProvider:
    """Priority: Groq > Mock. Free providers first."""
    if os.getenv("GROQ_API_KEY"):
        try:
            return GroqProvider()
        except LLMError as e:
            log.warning("groq_init_failed", extra={"error": str(e)})
    return MockProvider()


# === LLMTool wraps a provider with task-specific prompts =========

class LLMTool:
    name = "llm"

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    @property
    def provider_name(self) -> str:
        return self.provider.name

    # --- Single-shot explain (legacy; bridge to keep tests passing
    # while AnalyzerAgent is being refactored to tool calling) ----

    def explain(self, anomaly: Anomaly, profile: Client) -> str:
        prompt = (
            f"You are a wealth advisor. Client: {profile.name}, "
            f"risk profile {profile.risk_profile}.\n"
            f"Anomaly: detector={anomaly.detector}, "
            f"severity={anomaly.severity.value}, signal={anomaly.raw_signal}.\n"
            f"In 2 concise sentences, explain why this matters."
        )
        try:
            return self.provider.complete(prompt).strip()
        except LLMError:
            raise
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"explain failed: {e}") from e

    # --- Single-shot synthesis (InsightAgent) --------------------

    def synthesize(self, ctx: SessionContext) -> AdvisoryReport:
        anomalies_brief = "\n".join(
            f"- {a.detector} (severity={a.severity.value}, score={a.score:.2f}): "
            f"{a.explanation[:200]}"
            for a in ctx.anomalies
        ) or "(no kept anomalies)"
        historical = (
            ctx.historical_summary.summary_text
            if ctx.historical_summary else "(no history)"
        )
        prompt = (
            "You are an experienced wealth advisor. Produce a JSON advisory report.\n\n"
            f"Client: {ctx.client_profile.name}, "
            f"risk profile {ctx.client_profile.risk_profile}, "
            f"net worth ${ctx.client_profile.net_worth:,.0f}.\n"
            f"Historical context: {historical}\n\n"
            f"Kept anomalies (post-HITL):\n{anomalies_brief}\n\n"
            "Return ONLY valid JSON with this exact shape:\n"
            "{\n"
            '  "executive_summary": "...",\n'
            '  "top_concerns": ["...", "...", "..."],\n'
            '  "recommended_actions": ["...", "...", "..."],\n'
            '  "overall_risk_level": "low" | "medium" | "high",\n'
            '  "confidence_score": 0.0 to 1.0\n'
            "}"
        )
        try:
            raw = self.provider.complete(prompt, max_tokens=900).strip()
            if raw.startswith("```"):
                raw = raw.strip("`").lstrip("json").strip()
            data = json.loads(raw)
            return AdvisoryReport(
                client_id=ctx.client_id,
                generated_at=datetime.now(),
                executive_summary=data["executive_summary"],
                top_concerns=data["top_concerns"][:5],
                recommended_actions=data["recommended_actions"][:5],
                overall_risk_level=Severity(data["overall_risk_level"]),
                confidence_score=float(data["confidence_score"]),
                references_historical=ctx.historical_summary is not None,
            )
        except LLMError:
            raise
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            raise LLMError(f"synthesize output malformed: {e}") from e
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"synthesize failed: {e}") from e

    # --- Free-form follow-up Q&A (chatbot UI) --------------------

    def answer_question(
        self,
        ctx: SessionContext,
        question: str,
        chat_history: list[dict] | None = None,
    ) -> str:
        """Answer a follow-up question grounded in the session context.

        Used by the chatbot UI after the advisory report is generated, so the
        advisor can probe the agent with arbitrary text.
        """
        history = chat_history or []
        history_excerpt = "\n".join(
            f"{h['role']}: {h['content'][:160]}" for h in history[-6:]
        ) or "(no prior turns)"

        if ctx.client_profile is None:
            return "I don't have an active session yet. Please pick a client first."

        anomalies_summary = "\n".join(
            f"- {a.detector} (severity={a.severity.value}, score={a.score:.2f}): "
            f"{a.explanation[:200]}"
            for a in ctx.anomalies
        ) or "(no kept anomalies)"

        historical_note = (
            ctx.historical_summary.summary_text[:300]
            if ctx.historical_summary else "no prior history available"
        )

        report_summary = (
            ctx.report.executive_summary[:400]
            if ctx.report else "(report not yet generated)"
        )

        prompt = (
            "You are an AI assistant to a compliance officer at a wealth "
            "management firm. Answer the officer's question concisely "
            "(2-4 sentences), grounded ONLY in the session data shown below.\n\n"
            "CRITICAL RULES:\n"
            "1. You can EXPLAIN, INTERPRET, and ANSWER QUESTIONS about the "
            "session data. You CANNOT modify or update any data. If the "
            "officer asks you to correct, update, or change a value, "
            "acknowledge the correction as NOTED but be explicit that you "
            "did not actually mutate any record (in production this would "
            "route to the CRM team; in this demo no write happens).\n"
            "2. If the question is outside the session data, say so plainly "
            "rather than guessing.\n"
            "3. Do not claim to have taken actions you did not take.\n\n"
            f"Client: {ctx.client_profile.name}, "
            f"risk profile {ctx.client_profile.risk_profile}, "
            f"net worth ${ctx.client_profile.net_worth:,.0f}.\n\n"
            f"Historical context: {historical_note}\n\n"
            f"Kept anomalies:\n{anomalies_summary}\n\n"
            f"Report summary: {report_summary}\n\n"
            f"Recent conversation:\n{history_excerpt}\n\n"
            f"Officer's question: {question}"
        )
        try:
            return self.provider.complete(prompt, max_tokens=400).strip()
        except LLMError as e:
            return f"(LLM unavailable: {e}. Try again or check API key.)"

    # --- Multi-turn tool-calling (AnalyzerAgent) -----------------

    def chat(
        self,
        messages: list[ChatMessage],
        tools: list[dict],
        **kwargs,
    ) -> ChatMessage:
        """Delegates to the provider. Translated LLMError on failure."""
        try:
            return self.provider.chat_with_tools(messages, tools, **kwargs)
        except LLMError:
            raise
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"chat failed: {e}") from e
