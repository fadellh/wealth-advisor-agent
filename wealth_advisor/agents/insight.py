"""InsightAgent -- synthesize a structured advisory report."""
from __future__ import annotations

import logging
import time
from datetime import datetime

from wealth_advisor.errors import LLMError
from wealth_advisor.models import (
    AdvisoryReport, Anomaly, SessionContext, Severity, TraceEvent, emit_trace,
)
from wealth_advisor.tools.interfaces import ReportSynthesizerProtocol

log = logging.getLogger(__name__)


class InsightAgent:
    name = "insight"

    def __init__(self, llm: ReportSynthesizerProtocol | None = None) -> None:
        self.llm = llm

    def run(self, ctx: SessionContext) -> SessionContext:
        t0 = time.perf_counter()
        emit_trace(ctx, TraceEvent(
            timestamp=datetime.now(), agent=self.name, event="agent.insight.start"
        ))

        if self.llm is not None:
            try:
                report = self.llm.synthesize(ctx)
                ctx.report = report if report is not None else self._template_report(ctx)
            except LLMError as e:
                log.warning("llm.synthesize_failed", extra={"error": str(e)})
                ctx.warnings.append("llm_synthesize_failed")
                ctx.report = self._template_report(ctx)
            except Exception as e:  # noqa: BLE001 -- a misbehaving provider must
                # never abort the session. Symmetric with the analyzer's
                # fallback path (analyzer.py: try/except LLMError-then-fall-back).
                log.warning(
                    "llm.synthesize_unexpected_error",
                    extra={"error": str(e), "type": type(e).__name__},
                )
                ctx.warnings.append("llm_synthesize_unexpected_error")
                ctx.report = self._template_report(ctx)
        else:
            ctx.report = self._template_report(ctx)

        emit_trace(ctx, TraceEvent(
            timestamp=datetime.now(),
            agent=self.name,
            event="agent.insight.complete",
            duration_ms=(time.perf_counter() - t0) * 1000,
        ))
        return ctx

    @staticmethod
    def _template_report(ctx: SessionContext) -> AdvisoryReport:
        anomalies = ctx.anomalies
        risk = _aggregate_severity(anomalies)
        concerns = [
            f"{a.detector} (severity={a.severity.value}, score={a.score:.2f})"
            for a in anomalies[:5]
        ]
        actions = (
            ["Review flagged transactions with client", "Verify legitimacy of high-value transfers"]
            if anomalies else ["No material concerns; continue standard monitoring"]
        )
        summary = (
            f"Detected {len(anomalies)} material anomaly/anomalies for client "
            f"{ctx.client_profile.name}. Overall risk: {risk.value}. "
            f"{'Historical context informed this assessment.' if ctx.historical_summary else ''}"
        ).strip()
        confidence = 0.3 if ctx.warnings else 0.7
        return AdvisoryReport(
            client_id=ctx.client_id,
            generated_at=datetime.now(),
            executive_summary=summary,
            top_concerns=concerns,
            recommended_actions=actions,
            overall_risk_level=risk,
            confidence_score=confidence,
            references_historical=ctx.historical_summary is not None,
        )


def _aggregate_severity(anomalies: list[Anomaly]) -> Severity:
    if not anomalies:
        return Severity.LOW
    if any(a.severity == Severity.HIGH for a in anomalies):
        return Severity.HIGH
    if any(a.severity == Severity.MEDIUM for a in anomalies):
        return Severity.MEDIUM
    return Severity.LOW
