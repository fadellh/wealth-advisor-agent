"""DataFetcherAgent -- ingest client data, transactions, market, and LTM recall."""
from __future__ import annotations

import logging
import time
from datetime import datetime

from wealth_advisor.errors import MarketDataUnavailable
from wealth_advisor.models import SessionContext, TraceEvent, emit_trace
from wealth_advisor.tools.interfaces import (
    CRMProtocol, LongTermMemoryProtocol, MarketProtocol,
)

log = logging.getLogger(__name__)


class DataFetcherAgent:
    name = "data_fetcher"

    def __init__(
        self,
        crm: CRMProtocol,
        market: MarketProtocol,
        ltm: LongTermMemoryProtocol,
    ) -> None:
        self.crm = crm
        self.market = market
        self.ltm = ltm

    def run(self, ctx: SessionContext) -> SessionContext:
        t0 = time.perf_counter()
        emit_trace(ctx, TraceEvent(
            timestamp=datetime.now(), agent=self.name, event="agent.data_fetcher.start"
        ))

        # 1) Client + transactions (fatal on failure -- propagate)
        ctx.client_profile = self.crm.get_client(ctx.client_id)
        ctx.transactions = self.crm.get_transactions(ctx.client_id)
        log.info("crm.fetch_ok", extra={
            "session_id": ctx.session_id, "transactions": len(ctx.transactions)
        })

        # 2) Market (recoverable -- degrade to None)
        try:
            ctx.market_context = self.market.get_context()
        except MarketDataUnavailable as e:
            ctx.market_context = None
            ctx.warnings.append("market_data_unavailable")
            log.warning("market.fetch_failed", extra={"session_id": ctx.session_id, "error": str(e)})

        # 3) LTM recall (recoverable -- degrade to None)
        try:
            ctx.historical_summary = self.ltm.recall(ctx.client_id)
        except Exception as e:  # noqa: BLE001 -- LTM must never abort session
            ctx.historical_summary = None
            ctx.warnings.append("ltm_recall_failed")
            log.warning("ltm.recall_failed", extra={"session_id": ctx.session_id, "error": str(e)})

        emit_trace(ctx, TraceEvent(
            timestamp=datetime.now(),
            agent=self.name,
            event="agent.data_fetcher.complete",
            duration_ms=(time.perf_counter() - t0) * 1000,
        ))
        return ctx
