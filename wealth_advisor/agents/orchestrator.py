"""OrchestratorAgent -- central state machine. Routes between worker agents."""
from __future__ import annotations

import logging
import time
from datetime import datetime

from wealth_advisor.models import SessionContext, TraceEvent

log = logging.getLogger(__name__)


class OrchestratorAgent:
    name = "orchestrator"

    def __init__(self, fetcher, analyzer, insight, reviewer, ltm) -> None:
        self.fetcher = fetcher
        self.analyzer = analyzer
        self.insight = insight
        self.reviewer = reviewer
        self.ltm = ltm

    def run(self, ctx: SessionContext) -> SessionContext:
        t0 = time.perf_counter()
        ctx.trace.append(TraceEvent(
            timestamp=datetime.now(), agent=self.name, event="session.start"
        ))

        # INGEST
        ctx = self.fetcher.run(ctx)

        # ANALYZE
        ctx = self.analyzer.run(ctx)

        # HITL (only if anomalies present)
        if ctx.anomalies:
            ctx.trace.append(TraceEvent(
                timestamp=datetime.now(), agent=self.name,
                event="hitl.checkpoint.start",
                payload={"to_review": len(ctx.anomalies)},
            ))
            decisions = self.reviewer.review_anomalies(ctx.anomalies, ctx)
            ctx.hitl_decisions = decisions
            kept = {d.anomaly_id for d in decisions if d.decision == "keep"}
            dismissed = len(ctx.anomalies) - len(kept)
            ctx.anomalies = [a for a in ctx.anomalies if a.id in kept]
            ctx.trace.append(TraceEvent(
                timestamp=datetime.now(), agent=self.name,
                event="hitl.checkpoint.decisions",
                payload={"kept": len(kept), "dismissed": dismissed},
            ))
        else:
            ctx.trace.append(TraceEvent(
                timestamp=datetime.now(), agent=self.name,
                event="hitl.checkpoint.skipped",
            ))

        # INSIGHT
        ctx = self.insight.run(ctx)

        # PERSIST (side effect -- failure must not abort session)
        try:
            self.ltm.save(
                ctx.client_id, ctx.report, ctx.anomalies, ctx.hitl_decisions
            )
            ctx.trace.append(TraceEvent(
                timestamp=datetime.now(), agent=self.name, event="memory.ltm.save"
            ))
        except Exception as e:  # noqa: BLE001 -- never let LTM failure kill the session
            log.error("ltm.save_failed", extra={"session_id": ctx.session_id, "error": str(e)})
            ctx.warnings.append("ltm_save_failed")

        ctx.trace.append(TraceEvent(
            timestamp=datetime.now(),
            agent=self.name,
            event="session.end",
            duration_ms=(time.perf_counter() - t0) * 1000,
        ))
        return ctx
