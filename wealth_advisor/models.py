"""Pydantic models — the single source of truth for all data shapes."""
from __future__ import annotations

import logging
from datetime import datetime
from enum import Enum
from typing import Callable, Literal, Optional

from pydantic import BaseModel, Field, PrivateAttr

log = logging.getLogger(__name__)


# === DOMAIN ENTITIES ===

class Client(BaseModel):
    id: str
    name: str
    age: int
    risk_profile: Literal["conservative", "moderate", "aggressive"]
    net_worth: float
    country: str
    occupation: str


class Transaction(BaseModel):
    id: str
    client_id: str
    timestamp: datetime
    amount: float
    currency: str
    category: str
    merchant: str
    country: str


class MarketSnapshot(BaseModel):
    asof: datetime
    indices: dict[str, float]
    fx_rates: dict[str, float]
    notes: str | None = None


# === SEVERITY ENUM ===

class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# === ANOMALY ===

class Anomaly(BaseModel):
    id: str
    transaction_id: str
    type: Literal["statistical", "rule", "hybrid"]
    detector: str
    score: float = Field(ge=0.0, le=1.0)
    severity: Severity
    explanation: str = ""
    raw_signal: dict = Field(default_factory=dict)


class AnomalyDecision(BaseModel):
    anomaly_id: str
    decision: Literal["keep", "dismiss"]
    reviewer: str
    note: str | None = None


# === REPORTING ===

class AdvisoryReport(BaseModel):
    client_id: str
    generated_at: datetime
    executive_summary: str
    top_concerns: list[str] = Field(default_factory=list, max_length=5)
    recommended_actions: list[str] = Field(default_factory=list, max_length=5)
    overall_risk_level: Severity
    confidence_score: float = Field(ge=0.0, le=1.0)
    references_historical: bool = False


class HistoricalSummary(BaseModel):
    last_session_at: datetime | None = None
    past_anomaly_count: int = 0
    past_risk_trend: list[Severity] = Field(default_factory=list)
    summary_text: str = ""


# === TRACE ===

class TraceEvent(BaseModel):
    timestamp: datetime
    agent: str
    event: str
    duration_ms: float | None = None
    payload: dict = Field(default_factory=dict)


# === SESSION CONTEXT (the "folder" passed between agents) ===

class SessionContext(BaseModel):
    """In-memory session state. Single-writer rule: each field owned by one agent."""
    session_id: str
    client_id: str
    started_at: datetime

    # populated by DataFetcherAgent
    client_profile: Client | None = None
    transactions: list[Transaction] = Field(default_factory=list)
    market_context: MarketSnapshot | None = None
    historical_summary: HistoricalSummary | None = None

    # populated by AnalyzerAgent
    anomalies: list[Anomaly] = Field(default_factory=list)

    # populated by HumanReviewer
    hitl_decisions: list[AnomalyDecision] = Field(default_factory=list)

    # populated by InsightAgent
    report: AdvisoryReport | None = None

    # cross-cutting
    trace: list[TraceEvent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    # Optional real-time trace subscriber. Set by the Streamlit UI to receive
    # each TraceEvent the instant it is emitted. Never serialized.
    _on_trace_event: Optional[Callable[["TraceEvent"], None]] = PrivateAttr(default=None)

    model_config = {"arbitrary_types_allowed": True}


def emit_trace(ctx: "SessionContext", event: TraceEvent) -> None:
    """Append a TraceEvent to ctx.trace and notify any live subscriber.

    The subscriber callback runs synchronously inside the agent loop. We catch
    every exception so a misbehaving UI hook cannot bring down the compliance
    workflow — observability is best-effort, the audit log is not.
    """
    ctx.trace.append(event)
    cb = ctx._on_trace_event
    if cb is not None:
        try:
            cb(event)
        except Exception:  # noqa: BLE001
            log.exception("on_trace_event subscriber raised; ignoring")
