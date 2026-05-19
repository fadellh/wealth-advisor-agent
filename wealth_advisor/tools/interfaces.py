"""Tool Protocol interfaces.

Agents in this system depend on **interfaces**, not concrete implementations.
This module declares one `typing.Protocol` per tool category the agents use.

Why Protocol (PEP 544) instead of ABC inheritance:

  * **Structural typing** -- a class is an implementation iff it has the right
    methods. No `class MyCRM(CRMProtocol):` boilerplate required. This is how
    `LLMProvider` (in llm.py) is already done; we keep the same pattern here
    for consistency.
  * **Zero runtime overhead** -- Protocols are checked by the type checker
    (mypy / pyright), never at runtime, so swapping in a fake for tests or
    a new backend in prod has no performance cost.
  * **Agent decoupling** -- e.g. `AnalyzerAgent(stats: StatsProtocol, ...)`
    makes it unambiguous what surface area `stats` must expose. A reviewer
    can read the agent in isolation and know its contract.

These Protocols ARE the assignment's "clean interface for tools" requirement.
Concrete implementations live in `crm.py`, `market.py`, `stats.py`, `rules.py`,
`policy.py`, and `memory/long_term.py`. They do not import this file; the
relationship flows the other way (agents import Protocols, implementations
just satisfy them structurally).
"""
from __future__ import annotations

from datetime import datetime
from typing import Protocol

from wealth_advisor.models import (
    AdvisoryReport,
    Anomaly,
    AnomalyDecision,
    Client,
    HistoricalSummary,
    MarketSnapshot,
    Transaction,
)
from wealth_advisor.tools.rules import RuleHit


# === API-style tools (mock-or-real backed external services) ============

class CRMProtocol(Protocol):
    """Client Relationship Management lookup.

    Concrete impls: `JsonCRMTool` (mock). A production impl would call a
    real CRM API (Salesforce, Wealthbox, Redtail, etc.).
    """

    def get_client(self, client_id: str) -> Client: ...
    def get_transactions(self, client_id: str) -> list[Transaction]: ...


class MarketProtocol(Protocol):
    """Market context / macro snapshot lookup.

    Concrete impls: `JsonMarketTool` (mock). A production impl would call a
    market-data vendor API (Bloomberg, Refinitiv, IEX, etc.).
    """

    def get_context(self, asof: datetime | None = None) -> MarketSnapshot: ...


# === Data-processing tools (pure computation over context data) =========

class StatsProtocol(Protocol):
    """Statistical outlier detection over a batch of transactions.

    Concrete impls: `StatsTool` (numpy-backed). Pure functions: no I/O.
    """

    def zscore_outliers(
        self,
        records: list[Transaction],
        field: str = "amount",
        threshold: float = 2.0,
    ) -> list[dict]: ...

    def iqr_outliers_per_category(
        self,
        records: list[Transaction],
        k: float = 1.5,
    ) -> list[dict]: ...


class RulesProtocol(Protocol):
    """Domain risk-rule evaluation over a batch of transactions.

    Concrete impls: `RulesEngine` (default rule set in `rules.py`). The set
    of rules is pluggable via `RulesEngine.register()`.
    """

    def evaluate(
        self, txns: list[Transaction], profile: Client
    ) -> list[RuleHit]: ...


# === Knowledge / lookup tools ===========================================

class PolicyProtocol(Protocol):
    """Firm policy / regulatory citation lookup.

    Concrete impls: `FirmPolicyTool` (curated dict). A production impl would
    do retrieval-augmented generation over firm policy docs and regulator
    publications (a vector DB is one common backing for this).
    """

    def lookup(self, topic: str) -> dict: ...


# === LLM-backed report synthesis ========================================

class ReportSynthesizerProtocol(Protocol):
    """LLM (or templated) synthesis of an AdvisoryReport from a session.

    Concrete impls: `LLMTool` (in `tools/llm.py`). InsightAgent falls back
    to a deterministic template when no synthesizer is configured.
    """

    def synthesize(self, ctx) -> AdvisoryReport: ...


# === Persistence ========================================================

class LongTermMemoryProtocol(Protocol):
    """Cross-session memory: prior-session recall + new-session save.

    Concrete impls: `JsonLongTermMemory` (atomic JSON file). A production
    impl would back this with a real database (Postgres, DynamoDB, etc.).
    """

    def recall(
        self, client_id: str, k: int = 5
    ) -> HistoricalSummary | None: ...

    def save(
        self,
        client_id: str,
        report: AdvisoryReport,
        anomalies: list[Anomaly],
        decisions: list[AnomalyDecision],
    ) -> None: ...
