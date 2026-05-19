"""OrchestratorAgent -- central state machine. Routes between worker agents.

Exposes three entry points:

  * `run(ctx)`            -- full single-shot session including HITL via the
                             injected reviewer. Used by the CLI.
  * `run_pre_hitl(ctx)`   -- ingest + analyze only. Returns ctx with anomalies
                             but stops short of human review.
  * `run_post_hitl(ctx)`  -- insight + persist, assuming HITL decisions have
                             already been applied to ctx.

The split-resume pattern is needed by the chatbot UI, which interleaves the
HITL phase across multiple chat turns. CLI and tests still use `run()`.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime

from wealth_advisor.agents.base import Agent
from wealth_advisor.hitl import HumanReviewer
from wealth_advisor.models import (
    AnomalyDecision, SessionContext, TraceEvent, emit_trace,
)
from wealth_advisor.tools.interfaces import LongTermMemoryProtocol

log = logging.getLogger(__name__)


class OrchestratorAgent:
    name = "orchestrator"

    def __init__(
        self,
        fetcher: Agent,
        analyzer: Agent,
        insight: Agent,
        reviewer: HumanReviewer,
        ltm: LongTermMemoryProtocol,
    ) -> None:
        self.fetcher = fetcher
        self.analyzer = analyzer
        self.insight = insight
        self.reviewer = reviewer
        self.ltm = ltm

    # === Single-shot path (used by CLI, AutoReviewer flows) =====

    def run(self, ctx: SessionContext) -> SessionContext:
        ctx = self.run_pre_hitl(ctx)
        if ctx.anomalies:
            emit_trace(ctx, TraceEvent(
                timestamp=datetime.now(), agent=self.name,
                event="hitl.checkpoint.start",
                payload={"to_review": len(ctx.anomalies)},
            ))
            decisions = self.reviewer.review_anomalies(ctx.anomalies, ctx)
            ctx = self.apply_hitl_decisions(ctx, decisions)
        else:
            emit_trace(ctx, TraceEvent(
                timestamp=datetime.now(), agent=self.name,
                event="hitl.checkpoint.skipped",
            ))
        ctx = self.run_post_hitl(ctx)
        return ctx

    # === Split-resume entry points (used by chatbot UI) =========

    def run_pre_hitl(self, ctx: SessionContext) -> SessionContext:
        """INGEST + ANALYZE. Returns ctx populated with anomalies."""
        emit_trace(ctx, TraceEvent(
            timestamp=datetime.now(), agent=self.name, event="session.start"
        ))
        ctx = self.fetcher.run(ctx)
        ctx = self.analyzer.run(ctx)
        return ctx

    def apply_hitl_decisions(
        self,
        ctx: SessionContext,
        decisions: list[AnomalyDecision],
    ) -> SessionContext:
        """Filter ctx.anomalies to only those marked keep. Record decisions."""
        ctx.hitl_decisions = decisions
        kept = {d.anomaly_id for d in decisions if d.decision == "keep"}
        dismissed = len(ctx.anomalies) - len(kept)
        ctx.anomalies = [a for a in ctx.anomalies if a.id in kept]
        emit_trace(ctx, TraceEvent(
            timestamp=datetime.now(), agent=self.name,
            event="hitl.checkpoint.decisions",
            payload={"kept": len(kept), "dismissed": dismissed},
        ))
        return ctx

    def run_post_hitl(self, ctx: SessionContext) -> SessionContext:
        """INSIGHT + PERSIST."""
        t0 = time.perf_counter()
        ctx = self.insight.run(ctx)

        try:
            self.ltm.save(
                ctx.client_id, ctx.report, ctx.anomalies, ctx.hitl_decisions
            )
            emit_trace(ctx, TraceEvent(
                timestamp=datetime.now(), agent=self.name, event="memory.ltm.save"
            ))
        except Exception as e:  # noqa: BLE001 -- never let LTM failure kill the session
            log.error("ltm.save_failed", extra={"session_id": ctx.session_id, "error": str(e)})
            ctx.warnings.append("ltm_save_failed")

        emit_trace(ctx, TraceEvent(
            timestamp=datetime.now(),
            agent=self.name,
            event="session.end",
            duration_ms=(time.perf_counter() - t0) * 1000,
        ))
        return ctx
