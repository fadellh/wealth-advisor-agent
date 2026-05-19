"""LLM tool -- provider abstraction with Mock + Groq, auto-fallback chain."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Protocol

from wealth_advisor.errors import LLMError
from wealth_advisor.models import AdvisoryReport, Anomaly, Client, SessionContext, Severity

log = logging.getLogger(__name__)


# --- Provider Protocol -------------------------------------------

class LLMProvider(Protocol):
    name: str
    def complete(self, prompt: str, **kwargs) -> str: ...


# --- Mock provider (deterministic, no API key) -------------------

class MockProvider:
    """Returns sensible templated output. Default fallback. Zero cost."""
    name = "mock"

    def complete(self, prompt: str, **kwargs) -> str:
        # Heuristic templates based on prompt content
        if "synthesize" in prompt.lower() or "advisory report" in prompt.lower() or "return only valid json" in prompt.lower():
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
        # Explanation path
        return (
            "This transaction stands out against the client's typical pattern. "
            "Given the client's risk profile, it merits closer review by the advisor."
        )


# --- Groq (free tier) --------------------------------------------

class GroqProvider:
    name = "groq"

    def __init__(self, model: str = "llama-3.1-8b-instant") -> None:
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
                max_tokens=kwargs.get("max_tokens", 600),
            )
            return resp.choices[0].message.content or ""
        except Exception as e:  # noqa: BLE001 -- translate ANY SDK failure
            raise LLMError(f"groq.complete failed: {e}") from e


# --- Provider chooser --------------------------------------------

def get_default_provider() -> LLMProvider:
    """Priority: Groq > Gemini > OpenAI > Mock. Free tiers first."""
    if os.getenv("GROQ_API_KEY"):
        try:
            return GroqProvider()
        except LLMError as e:
            log.warning("groq_init_failed", extra={"error": str(e)})
    # Gemini and OpenAI are sketched in the design doc and could be added here
    # behind the same Protocol. Mock is the safe default.
    return MockProvider()


# --- LLMTool wraps a provider with task-specific prompts ---------

class LLMTool:
    name = "llm"

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    @property
    def provider_name(self) -> str:
        return self.provider.name

    def explain(self, anomaly: Anomaly, profile: Client) -> str:
        prompt = (
            f"You are an experienced wealth advisor.\n"
            f"Client: {profile.name}, age {profile.age}, "
            f"risk profile {profile.risk_profile}, "
            f"net worth ${profile.net_worth:,.0f}.\n"
            f"An anomaly was flagged by detector '{anomaly.detector}' "
            f"with severity {anomaly.severity.value}.\n"
            f"Raw signal: {anomaly.raw_signal}\n\n"
            f"In 2-3 concise sentences, explain why this matters and what the "
            f"advisor should consider. Avoid generic phrasing."
        )
        try:
            return self.provider.complete(prompt).strip()
        except LLMError:
            raise
        except Exception as e:  # noqa: BLE001 -- defensive
            raise LLMError(f"explain failed: {e}") from e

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
            # strip ``` fences if the model added them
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
