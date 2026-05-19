# Wealth Advisor Agent — Design Spec

**Date:** 2026-05-19
**Author:** Fadel Lukman Hakim
**Context:** Technical assignment for AI Engineer (Agent Systems) role. 24-hour
deadline; this spec drives a ~5-8 hour implementation effort.

---

## 1. Overview

A multi-agent system that simulates a Wealth Advisor Assistant. Given a
client ID, it ingests financial data, performs hybrid anomaly detection,
optionally pauses for human review, and produces a structured advisory report
that is persisted to long-term memory for future sessions.

The system is exposed as:

- A reusable Python package (`wealth_advisor/`) — the "backend".
- A Streamlit UI (`app/streamlit_app.py`) — a pure presentation layer.
- A CLI runner (`python -m wealth_advisor run --client C001`) — for graders
  and automated runs.

---

## 2. Goals & Non-Goals

### Goals

- Satisfy every core requirement of the assignment (orchestrator, ≥2 specialized
  agents, tool abstraction, error handling, logging).
- Implement both bonus items (memory layer, HITL checkpoint) with care.
- Ship a system where the grader can run **one command** with **zero external
  setup** and see end-to-end behavior.
- Make architectural decisions defensible at interview level — every choice
  must have a clear "why" tied to scope, modularity, or signal strength.

### Non-Goals

- Production scale (single user, single session at a time).
- Real CRM / market data integration (mock data per the assignment).
- LLM evaluation framework (eval datasets, A/B testing prompts) — out of scope
  for take-home, listed as "future work".
- Distributed tracing, async I/O, vector memory — explicitly deferred.
- UI polish beyond functional clarity.

---

## 3. Architecture

### 3.1 State Machine (Orchestration Flow)

```
            START (client_id)
                  |
                  v
          +------------------+
          |     INGEST       |   DataFetcherAgent
          |  (CRM, Market,   |   - CRMTool.get_client
          |   LTM recall)    |   - MarketTool.get_context
          +--------+---------+   - LongTermMemory.recall
                   |
                   v
          +------------------+
          |     ANALYZE      |   AnalyzerAgent
          |  (stats, rules,  |   - StatsTool (z-score, IQR)
          |  LLM explain)    |   - RulesEngine
          +--------+---------+   - LLMTool.explain
                   |
            anomaly_count > 0 ?
              /            \
           yes              no
            |                \
            v                 |
   +------------------+        |
   |  HITL CHECKPOINT |        |
   |  HumanReviewer   |        |
   |  - keep/dismiss  |        |
   +--------+---------+        |
            |                  |
            +---------+--------+
                      |
                      v
            +------------------+
            |     INSIGHT      |   InsightAgent
            |  (LLM synthesize)|   - LLMTool.synthesize
            +--------+---------+
                     |
                     v
            +------------------+
            |     PERSIST      |   Orchestrator
            |  - LTM.save      |   - emit final JSON
            +--------+---------+
                     |
                     v
                    END
```

The "anomaly_count > 0?" branch is the routing decision that justifies calling
this an orchestrator rather than a linear pipeline.

### 3.2 Layered Architecture

```
+---------------------------------------------------------------+
|  PRESENTATION                  app/                           |
|  - streamlit_app.py            (UI + visual HITL)             |
|  - api.py (future)             (FastAPI wrapper, deferred)    |
+---------------------------------------------------------------+
|  APPLICATION                   wealth_advisor/                |
|  - WealthAdvisorApp            (composition root, DI wiring)  |
|  - cli.py                      (CLI runner)                   |
+---------------------------------------------------------------+
|  AGENT LAYER                   wealth_advisor/agents/         |
|  - OrchestratorAgent           (state-machine controller)     |
|  - DataFetcherAgent                                           |
|  - AnalyzerAgent                                              |
|  - InsightAgent                                               |
|  - base.py                     (Agent protocol)               |
+---------------------------------------------------------------+
|  TOOL ABSTRACTION              wealth_advisor/tools/          |
|  - CRMTool                     - MarketTool                   |
|  - StatsTool                   - RulesEngine                  |
|  - LLMTool (4 providers)                                      |
+---------------------------------------------------------------+
|  MEMORY                        wealth_advisor/memory/         |
|  - SessionContext (STM)        - LongTermMemory (LTM, JSON)   |
+---------------------------------------------------------------+
|  MODELS + INFRA                wealth_advisor/                |
|  - models.py (pydantic)        - logging_config.py            |
|  - hitl.py (protocol)          - errors.py                    |
+---------------------------------------------------------------+
```

**Dependency rule:** dependencies always point downward. Streamlit can import
`WealthAdvisorApp`; `WealthAdvisorApp` must not import Streamlit. Agents can
use tools; tools must not know about agents. This is the hexagonal / ports-
and-adapters pattern. It is the single mechanism that lets us swap any layer
(Streamlit → FastAPI, OpenAI → Groq, JSON LTM → Postgres) without touching
the others.

### 3.3 Hub-and-Spoke Agent Organization

```
                  +--------------------------------+
                  |     OrchestratorAgent          |
                  |  (state machine + routing)     |
                  +-+--------+----------+--------+-+
                    |        |          |        |
              dispatch dispatch    ask review dispatch
                    |        |          |        |
                    v        v          v        v
              +--------+ +--------+ +-------+ +---------+
              | Data   | |Analyzer| | Human | | Insight |
              | Fetcher| | Agent  | |Reviewer| | Agent   |
              +--------+ +--------+ +-------+ +---------+
```

Worker agents never call each other. All communication flows through the
orchestrator via `SessionContext`. This eliminates one class of bugs
("race condition between agents") at the design level.

---

## 4. Components

### 4.1 Worker Agents

Each agent implements the `Agent` protocol:

```python
class Agent(Protocol):
    name: str
    def run(self, ctx: SessionContext) -> SessionContext: ...
```

#### `DataFetcherAgent`

| Aspect | Detail |
|---|---|
| Purpose | Gather all data needed for one analysis session |
| Input | `ctx.client_id` |
| Tools used | `CRMTool`, `MarketTool`, `LongTermMemory` |
| Output (to ctx) | `client_profile`, `transactions`, `market_context`, `historical_summary` |
| Error behavior | `MarketTool` failure → warning, continue with `market_context=None`. `CRMTool` failure → propagate `ClientNotFoundError` (if the client doesn't exist) or `DataUnavailableError` (if the API itself fails). |

#### `AnalyzerAgent` (LLM-driven ReAct loop)

| Aspect | Detail |
|---|---|
| Purpose | Investigate transactions autonomously using a tool-calling LLM loop |
| Input | `ctx.transactions`, `ctx.client_profile`, `ctx.historical_summary` |
| Tools exposed to LLM | `calculate_zscore_outliers`, `calculate_iqr_outliers`, `evaluate_rules`, `check_historical_context` |
| Output (to ctx) | `anomalies: list[Anomaly]` composed from tool outputs |
| Error behavior | LLM failure → deterministic fallback (run all detectors). Max turns → use signals gathered so far. |

The Analyzer exercises **real agency**. It is the agent the reviewer probes
when evaluating "is this a real agent system?". The implementation is a
ReAct-style loop:

1. Build a conversation: `[system_prompt, user_briefing]`.
2. Call the LLM with the conversation **plus the tool function schemas**.
3. LLM returns either a `tool_calls` response (investigate further) or a
   final natural-language `content` response (done).
4. If tool calls, execute each, append the result as a `role=tool` message,
   loop back to step 2.
5. Stop on final content or when `MAX_REACT_TURNS = 8` is reached.

After the loop, raw tool outputs are deterministically composed into
`Anomaly` objects. The LLM does NOT produce structured anomaly schemas
directly — it chooses what to investigate; code shapes the signals.

**Why this split (LLM picks strategy + code shapes data):**
- The LLM has real agency that reviewers can probe by changing inputs
- The structured output (`Anomaly`) is never malformed — schema enforced by code
- Reliability and probeability in one design

**Fallback path:** if `llm=None` or the LLM throws, the agent runs all
detectors deterministically. The system never breaks because the LLM is
unavailable.

**Anomaly IDs are deterministic** (derived from `transaction_id`). This
matters because the Streamlit UI re-runs the orchestrator after the human
submits HITL decisions — random IDs would not match across runs and the
keep/dismiss decisions would be lost.

#### `InsightAgent`

| Aspect | Detail |
|---|---|
| Purpose | Synthesize a structured advisory report |
| Input | `ctx.client_profile`, `ctx.anomalies` (post-HITL), `ctx.market_context`, `ctx.historical_summary` |
| Tools used | `LLMTool.synthesize` |
| Output (to ctx) | `ctx.report: AdvisoryReport` (pydantic) |
| Error behavior | LLM failure → skeleton report built from template + anomaly list, `confidence_score = 0.3` as degradation signal. |

The output is a **structured** pydantic object, not free-form LLM text. This
guarantees downstream consumers (Streamlit UI, future API) can always render
the result without special-casing.

### 4.2 OrchestratorAgent

The orchestrator is also an `Agent`. Its `run` method executes the state
machine described in §3.1. All dependencies are injected via the constructor:

```python
class OrchestratorAgent:
    name = "orchestrator"

    def __init__(self, fetcher, analyzer, insight, reviewer, ltm):
        self.fetcher = fetcher
        self.analyzer = analyzer
        self.insight = insight
        self.reviewer = reviewer
        self.ltm = ltm

    def run(self, ctx: SessionContext) -> SessionContext:
        ctx = self.fetcher.run(ctx)
        ctx = self.analyzer.run(ctx)
        if ctx.anomalies:
            decisions = self.reviewer.review_anomalies(ctx.anomalies, ctx)
            ctx.hitl_decisions = decisions
            kept_ids = {d.anomaly_id for d in decisions if d.decision == "keep"}
            ctx.anomalies = [a for a in ctx.anomalies if a.id in kept_ids]
        ctx = self.insight.run(ctx)
        self.ltm.save(ctx.client_id, ctx.report, ctx.anomalies, ctx.hitl_decisions)
        return ctx
```

Treating the orchestrator as an `Agent` enables composability (a higher-level
orchestrator could wrap this one) and symmetry (one protocol, one mental model).

### 4.3 Tools

```python
class CRMTool(Protocol):
    def get_client(self, client_id: str) -> Client: ...
    def get_transactions(self, client_id: str) -> list[Transaction]: ...

class MarketTool(Protocol):
    def get_context(self, asof: datetime | None = None) -> MarketSnapshot: ...

class StatsTool:
    def zscore_outliers(self, records, field: str, threshold: float = 2.5) -> list: ...
    def iqr_outliers_per_category(self, records) -> list: ...

class RulesEngine:
    def register(self, name: str, rule_fn): ...
    def evaluate(self, txns, profile) -> list[RuleHit]: ...

class LLMTool:
    def __init__(self, provider: LLMProvider): ...
    def explain(self, anomaly: Anomaly, profile: Client) -> str: ...
    def synthesize(self, ctx: SessionContext) -> AdvisoryReport: ...
```

Tools come in two shapes — external (`CRMTool`, `MarketTool`, `LLMTool`) and
internal computation (`StatsTool`, `RulesEngine`) — but they share the same
contract: a clean interface that agents depend on, not raw implementations.

### 4.4 LLM Provider Abstraction

```python
class LLMProvider(Protocol):
    name: str
    def complete(self, prompt: str, **kwargs) -> str: ...

# Implementations
class MockProvider:    """Templated. Zero cost. Deterministic. Default fallback."""
class GroqProvider:    """GROQ_API_KEY. Free tier. Llama 3.x. Fastest."""
class GeminiProvider:  """GEMINI_API_KEY. Free tier. Gemini 2.0 Flash."""
class OpenAIProvider:  """OPENAI_API_KEY. Paid. gpt-4o-mini default."""

def get_default_provider() -> LLMProvider:
    # Priority: free providers first so reviewers can run with zero spend.
    if os.getenv("GROQ_API_KEY"):   return GroqProvider()
    if os.getenv("GEMINI_API_KEY"): return GeminiProvider()
    if os.getenv("OPENAI_API_KEY"): return OpenAIProvider()
    return MockProvider()
```

The `MockProvider` is critical: it guarantees the system runs end-to-end with
no API keys, so any reviewer can execute the codebase without spending money.

---

## 5. Data Flow

### 5.1 SessionContext (the "folder" passed between agents)

```python
class SessionContext(BaseModel):
    session_id: str
    client_id: str
    started_at: datetime

    # populated by DataFetcherAgent
    client_profile: Client | None = None
    transactions: list[Transaction] = []
    market_context: MarketSnapshot | None = None
    historical_summary: HistoricalSummary | None = None

    # populated by AnalyzerAgent
    anomalies: list[Anomaly] = []

    # populated by HumanReviewer
    hitl_decisions: list[AnomalyDecision] = []

    # populated by InsightAgent
    report: AdvisoryReport | None = None

    # cross-cutting
    trace: list[TraceEvent] = []
    warnings: list[str] = []
```

Single-writer rule: each field is written by exactly one agent. Other agents
read it. This eliminates ambiguous ownership and makes mental tracing trivial.

### 5.2 Domain Models

```python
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
    amount: float                  # positive=inflow, negative=outflow
    currency: str
    category: str
    merchant: str
    country: str

class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class Anomaly(BaseModel):
    id: str
    transaction_id: str
    type: Literal["statistical", "rule", "hybrid"]
    detector: str
    score: float
    severity: Severity
    explanation: str
    raw_signal: dict

class AnomalyDecision(BaseModel):
    anomaly_id: str
    decision: Literal["keep", "dismiss"]
    reviewer: str
    note: str | None = None

class AdvisoryReport(BaseModel):
    client_id: str
    generated_at: datetime
    executive_summary: str
    top_concerns: list[str] = Field(max_length=5)
    recommended_actions: list[str] = Field(max_length=5)
    overall_risk_level: Severity
    confidence_score: float = Field(ge=0.0, le=1.0)
    references_historical: bool

class HistoricalSummary(BaseModel):
    last_session_at: datetime | None
    past_anomaly_count: int
    past_risk_trend: list[Severity]
    summary_text: str

class TraceEvent(BaseModel):
    timestamp: datetime
    agent: str
    event: str
    duration_ms: float | None = None
    payload: dict = Field(default_factory=dict)
```

### 5.3 Final Output Shape

The CLI and Streamlit emit the same JSON shape:

```jsonc
{
  "session_id": "s-2026-05-19-14:30",
  "client_id": "C001",
  "client_name": "Pak Budi",
  "generated_at": "2026-05-19T14:30:42",
  "report": {
    "executive_summary": "…",
    "top_concerns": ["…", "…", "…"],
    "recommended_actions": ["…", "…", "…"],
    "overall_risk_level": "medium",
    "confidence_score": 0.78,
    "references_historical": true
  },
  "anomalies": [
    {
      "id": "a-7f3c",
      "transaction_id": "txn-1043",
      "type": "hybrid",
      "detector": "rule_large_outflow + zscore_amount",
      "score": 0.92,
      "severity": "high",
      "explanation": "…",
      "decision": "keep"
    }
  ],
  "metadata": {
    "agents_executed": ["data_fetcher", "analyzer", "human_reviewer", "insight"],
    "llm_provider_used": "groq:llama-3.1-70b",
    "llm_calls": 4,
    "total_duration_ms": 2840,
    "hitl_triggered": true,
    "warnings": [],
    "trace_summary": [
      {"t":"+0ms", "agent":"orchestrator", "event":"session.start"},
      {"t":"+12ms", "agent":"data_fetcher", "event":"crm.fetch_ok"}
    ]
  }
}
```

`metadata` is for the reviewer, not the end advisor. Including the trace makes
the output a single self-contained audit artifact.

---

## 6. Memory Layer

### 6.1 Short-Term Memory

The `SessionContext` itself. Lives in memory. No additional API.

### 6.2 Long-Term Memory

Persistent, JSON-backed, accessed via the `LongTermMemory` protocol:

```python
class LongTermMemory(Protocol):
    def recall(self, client_id: str, k: int = 5) -> HistoricalSummary | None: ...
    def save(
        self,
        client_id: str,
        report: AdvisoryReport,
        anomalies: list[Anomaly],
        decisions: list[AnomalyDecision],
    ) -> None: ...
```

The default implementation is `JsonLongTermMemory`, backed by
`data/long_term_memory.json`.

**Storage decisions:**

- **Stored:** truncated executive summary, top concerns, anomaly count, risk
  level, timestamp.
- **Not stored:** full transactions, raw LLM output, PII beyond name/id.
- **Rationale:** privacy (less sensitive data persisted), token cost (smaller
  prompts when recall is fed back to the LLM), and conceptual scope (LTM is
  "useful memory for next session", not a data warehouse).

**Atomic writes:** write to a temp file, then `Path.replace()` (POSIX atomic
rename). Guards against corruption if the process is killed mid-write.

**Capped history:** keep the last 50 entries per client. Keeps the file small
and read/write fast. Production would use a real database.

### 6.3 LTM Lifecycle

- **Recall** runs in `INGEST` (DataFetcherAgent). Result populates
  `ctx.historical_summary`, which `InsightAgent` consumes for context.
- **Save** runs in `PERSIST` (orchestrator) after the report is finalized.
  Save failures are logged but do not abort the session.

---

## 7. Human-in-the-Loop Checkpoint

### 7.1 Placement

After `AnalyzerAgent`, before `InsightAgent`. The human reviews flagged
anomalies and decides which to keep or dismiss. Kept anomalies flow forward
to the report. Dismissed anomalies remain in `ctx.hitl_decisions` for audit
but are excluded from the report.

This is the meaningful checkpoint: the human is asked to judge the most
error-prone artifact (anomaly classification) and their decision shapes
downstream behavior.

### 7.2 Protocol

```python
class HumanReviewer(Protocol):
    name: str
    def review_anomalies(
        self,
        anomalies: list[Anomaly],
        ctx: SessionContext,
    ) -> list[AnomalyDecision]:
        ...
```

### 7.3 Implementations

- **`CLIReviewer`** — prints each anomaly and prompts for keep / dismiss / skip-all.
- **`StreamlitReviewer`** — renders cards with buttons. Because Streamlit
  reruns the script on every interaction, the reviewer raises
  `HITLPendingException` when decisions are not yet captured;
  `streamlit_app.py` catches it, renders the form, and re-invokes the app on
  submission.
- **`AutoReviewer`** — non-interactive. Keeps anomalies at or above a
  configured severity. Used in tests and CI.

The orchestrator does not know which implementation it has. That is
polymorphism, and it is the mechanism that lets the same agent code drive
both CLI and UI.

---

## 8. Error Handling

### 8.1 Exception Hierarchy

```
WealthAdvisorError
├── ToolUnavailableError          (recoverable)
│   ├── LLMError
│   └── MarketDataUnavailable
├── DataUnavailableError          (non-recoverable)
│   └── ClientNotFoundError
├── InvalidInputError             (validation, fail fast)
└── HITLPendingException          (control flow, not an error)
```

### 8.2 Fallback Matrix

| Failure | Severity | Behavior | User-visible result |
|---|---|---|---|
| `CRMTool` failure / unknown client | Fatal | `ClientNotFoundError` propagated | Clear error message; session aborts |
| `MarketTool` failure | Recoverable | `market_context = None`, warning recorded | Report generated; `warnings` lists the degradation |
| `LLMTool.explain` failure | Recoverable | Template explanation used | Anomaly still reported; explanation is terser |
| `LLMTool.synthesize` failure | Recoverable | Skeleton report from template; `confidence_score = 0.3` | Report exists; confidence signals degradation |
| `LongTermMemory.recall` failure | Recoverable | `historical_summary = None`, warning | Report generated without historical reference |
| `LongTermMemory.save` failure | Recoverable | Log error; session result not affected | User receives normal report; ops sees log |
| `HumanReviewer` exception (CLI) | Fatal | Propagated | Session aborts with clear message |
| Unexpected agent crash | Fatal | Propagated with stack trace | Session aborts; stack visible in log |

Recoverable failures always: continue with degraded output, record a warning
in `ctx.warnings`, and reflect degradation in `report.confidence_score`. There
is no silent failure.

### 8.3 Pattern

`try` blocks are narrowly scoped to the failing call. `except` clauses are
typed (no bare `except`). Each catch performs three actions: log the event,
record the warning to `ctx.warnings`, and invoke the fallback path.

---

## 9. Logging & Observability

### 9.1 Configuration

`wealth_advisor/logging_config.py` exposes one `setup_logging(level, log_file)`
function. Console output is human-readable; the file handler emits JSON
(via `python-json-logger`) for downstream tooling.

### 9.2 Levels

| Level | Use |
|---|---|
| DEBUG | Internal detail useful during development |
| INFO | Normal flow milestones (agent start/end, routing decisions) |
| WARNING | Recoverable degradation (fallbacks taken, missing market data) |
| ERROR | Non-recoverable failures, session aborts |
| CRITICAL | Reserved for system-wide unhealth (e.g., all providers down) |

### 9.3 Event Naming Convention

Dot-separated, machine-queryable:

```
session.start | session.end
agent.<name>.start | agent.<name>.complete | agent.<name>.error
tool.<name>.call | tool.<name>.success | tool.<name>.failure
hitl.checkpoint.start | hitl.checkpoint.decision | hitl.checkpoint.skipped
memory.ltm.recall | memory.ltm.save | memory.ltm.save_failed
orchestrator.routing.decision
```

Every log line includes `extra={"session_id": ..., "agent": ..., "event": ...}`.

### 9.4 Trace in Output

`ctx.trace` accumulates `TraceEvent`s and is included in the final JSON
under `metadata.trace_summary`. This is dual-channel observability: log files
for operators, in-output trace for any consumer of the result.

---

## 10. Testing Strategy

Coverage focus: critical paths, not surface area.

| Test | Priority | Notes |
|---|---|---|
| Tool unit tests (StatsTool, RulesEngine) | Must | Pure functions; deterministic |
| Mock LLM golden test | Must | Verifies the path used when no API key is set — the path reviewers will exercise |
| Orchestrator integration test | Must | End-to-end with AutoReviewer + mock tools; asserts report, HITL filtering, save |
| Error handling tests | Must | CRM failure, LLM failure → template fallback verified |
| Pydantic schema validation | Should | Cheap; clear signal |
| Streamlit UI tests | Skip | Manual smoke testing |
| Real LLM provider tests | Skip | Flaky, costly, not in CI |
| Performance / load | Skip | Out of scope |

`pytest` as the test runner. Tests live under `tests/` mirroring the package
structure where helpful.

---

## 11. Sample Data

Three deterministic mock clients, each demonstrating a distinct capability:

### `C001` — Pak Budi (Conservative Retiree)
- 62 yo, net worth $850k, conservative
- Planted anomalies: $25k Singapore wire (HIGH), restaurant spend 3.2σ (MEDIUM),
  off-hours transfer (LOW)
- Demonstrates: full HITL flow with mixed severities; risk-profile mismatch
  reasoning

### `C002` — Sari Widyaningtyas (Aggressive Young Investor)
- 29 yo, net worth $180k, aggressive
- No material anomalies
- Demonstrates: HITL skipped via routing; output remains structured; high
  confidence

### `C003` — Andrew Wijaya (Mid-Career Family)
- 41 yo, net worth $420k, moderate
- Planted anomalies: repeated transfers to a new merchant (HIGH), missed
  regular education payment (MEDIUM)
- Pre-populated long-term memory (3 prior sessions)
- Demonstrates: LTM-informed reporting; `references_historical = true`

Files:

```
data/
├── clients.json
├── transactions.json
├── market_context.json
└── long_term_memory.json
```

---

## 12. Time Budget (5-8h)

```
HOUR 1   Scaffolding & sample data
HOUR 2   Domain models & tools (no LLM yet)
HOUR 3   Agents & orchestrator core (CLI runs end-to-end via AutoReviewer)
HOUR 4   Memory + HITL protocols + LLM tool with provider chain
HOUR 5   Streamlit UI (presentation only)
HOUR 6   Logging, error handling polish, critical tests
HOUR 7   README + final polish + smoke test all 3 clients
HOUR 8   Buffer (bugfix, polish, or one optional extra)
```

Commit at the end of each hour even if WIP. Hard rule: by hour 7:30, stop
coding and write the README. A great README on a minimum codebase outscores
a great codebase with no README.

---

## 13. README Outline

The README is itself a deliverable. Sections:

1. **Quick Start (60 seconds)** — install, run-cli, run-ui, test
2. **Architecture** — state machine + layered diagrams
3. **Agent Interactions & Flow** — hub-and-spoke + data flow
4. **Key Decisions & Trade-offs** — see §15
5. **Assumptions** — see below
6. **Run Instructions** — CLI, Streamlit, env vars (all optional)
7. **Sample Output** — embedded JSON + UI screenshot
8. **Project Structure** — annotated tree
9. **Out of Scope** — explicit list
10. **What I'd Do Next** — production hardening teaser

---

## 14. Assumptions

- The assignment allows mock data and APIs.
- Single user, single session at a time. No concurrency or auth.
- "Anomaly" is defined operationally by the layered detection taxonomy in
  `analyzer.py`. Thresholds are domain heuristics; configurable.
- The three sample clients are designed for demonstration coverage, not
  realism.
- The reviewer may or may not have an LLM API key. The system must run with
  the mock provider out of the box.

---

## 15. Key Trade-offs (Defended Decisions)

| Decision | Alternative | Why this choice |
|---|---|---|
| Custom lightweight orchestrator | LangGraph | The rubric grades agent abstraction. A custom orchestrator makes the design visible; LangGraph would hide it. |
| JSON file LTM | SQLite / Postgres | Zero setup for reviewers; human-readable. SQLite is the next step. |
| Hybrid anomaly detection | Statistical only / LLM only | Stats give numerical evidence; rules give domain risk signals; LLM gives natural-language framing. Each layer contributes independently. |
| Streamlit + CLI dual mode | Streamlit only / CLI only | Reviewers and CI can both consume the system. UI demonstrates HITL visually. |
| Provider abstraction (4 LLMs) | OpenAI only | Cost-aware, vendor-agnostic, free-tier compatible for reviewers. Mock provider guarantees the system runs anywhere. |
| Pydantic structured output | Free-form LLM text | Guarantees the downstream UI never sees malformed data. |
| Orchestrator as Agent | Orchestrator as plain function | Symmetry, testability, composability. Matches spec language ("Orchestrator Agent"). |

---

## 16. Out of Scope (Future Work)

- Authentication, multi-user, multi-tenant
- Real CRM / market data integration
- Vector database for semantic LTM recall
- Distributed tracing (OpenTelemetry, Prometheus, Sentry)
- Streaming output and async I/O
- Model evaluation framework (eval datasets, A/B testing prompts)
- Backtesting / threshold tuning for anomaly rules
- LLM cost dashboard and budget guards
- FastAPI HTTP service (sketched as a future `app/api.py` wrapper)

These are listed in the README under "What I'd Do Next" to signal awareness
without overpromising the take-home scope.
