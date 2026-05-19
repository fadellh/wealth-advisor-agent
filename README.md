# Wealth Advisor Agent

A multi-agent system that processes a client's financial data, detects unusual
transactions, optionally pauses for human-in-the-loop review, and produces a
structured advisory report.

Built as a take-home assignment for an AI Engineer (Agent Systems) role.

---

## Quick Start (60 seconds)

```bash
# 1. install (creates .venv with Python 3.12 and pulls deps)
make install

# 2. run end-to-end with the mock LLM (no API key needed)
make run-cli

# 3. open the UI
make run-ui

# 4. run tests
make test
```

The system **runs out of the box with no API keys** -- a deterministic
`MockProvider` is the default fallback. For richer LLM output, set **one** of
these env vars (priority chain: Groq > Gemini > OpenAI > Mock):

```bash
export GROQ_API_KEY="..."        # free tier, fastest
# or: export GEMINI_API_KEY="..."
# or: export OPENAI_API_KEY="..."
```

Only `groq` is wired in this build; `gemini` and `openai` slots are sketched
in `wealth_advisor/tools/llm.py` and follow the same `LLMProvider` Protocol.

---

## Architecture

### State machine (orchestrator routing)

```
            START (client_id)
                  │
                  v
          ┌──────────────────┐
          │    INGEST        │  DataFetcherAgent
          │  CRM, Market,    │  (CRMTool, MarketTool, LongTermMemory)
          │   LTM recall     │
          └────────┬─────────┘
                   v
          ┌──────────────────┐
          │    ANALYZE       │  AnalyzerAgent
          │  stats + rules + │  (StatsTool, RulesEngine, LLMTool.explain)
          │  LLM explanation │
          └────────┬─────────┘
                   │
            anomaly_count > 0 ?
              /            \
           yes              no
            │                \
            v                 │
   ┌──────────────────┐        │
   │  HITL Checkpoint │        │
   │  HumanReviewer   │        │
   │  keep/dismiss    │        │
   └────────┬─────────┘        │
            └────────┬─────────┘
                     v
            ┌──────────────────┐
            │     INSIGHT      │  InsightAgent (LLMTool.synthesize)
            │  Advisory Report │
            └────────┬─────────┘
                     v
            ┌──────────────────┐
            │     PERSIST      │  Orchestrator (LongTermMemory.save)
            └────────┬─────────┘
                     v
                   END
```

The `anomaly_count > 0?` branch is the routing decision that distinguishes
this from a linear pipeline.

### Layered architecture (dependencies flow downward only)

```
┌──────────────────────────────────────────────────┐
│  PRESENTATION         app/streamlit_app.py       │
├──────────────────────────────────────────────────┤
│  APPLICATION          WealthAdvisorApp, cli.py   │
├──────────────────────────────────────────────────┤
│  AGENT                Orchestrator, DataFetcher, │
│                       Analyzer, Insight          │
├──────────────────────────────────────────────────┤
│  TOOL                 CRM, Market, Stats, Rules, │
│                       LLM (provider abstraction) │
├──────────────────────────────────────────────────┤
│  MEMORY               SessionContext (STM),      │
│                       JsonLongTermMemory (LTM)   │
├──────────────────────────────────────────────────┤
│  MODELS + INFRA       pydantic models, errors,   │
│                       logging, HITL protocol     │
└──────────────────────────────────────────────────┘
```

Dependencies flow downward only. Streamlit may import `WealthAdvisorApp`;
`WealthAdvisorApp` must not import Streamlit. Agents may use tools; tools
must not know about agents. This is the **hexagonal / ports-and-adapters**
pattern -- and the single mechanism that lets each layer be swapped
independently (Streamlit -> FastAPI, OpenAI -> Groq, JSON LTM -> Postgres).

### Hub-and-spoke agent organization

Worker agents never call each other. All communication flows through the
orchestrator via a shared `SessionContext` (the "folder" passed between
agents). This eliminates a class of bugs (cross-agent races, hidden coupling)
by design.

```
                  ┌──────────────────────────┐
                  │   OrchestratorAgent      │
                  │  (state machine + DI)    │
                  └─┬───┬──────┬─────┬───────┘
                    │   │      │     │
              dispatch  │     ask    dispatch
                    │   │   review   │
                    v   v      v     v
              ┌────────┐ ┌────────┐ ┌───────┐ ┌────────┐
              │ Data   │ │Analyzer│ │ Human │ │Insight │
              │Fetcher │ │ Agent  │ │Review.│ │ Agent  │
              └────────┘ └────────┘ └───────┘ └────────┘
```

---

## Agent Interactions

| Agent | Role | Tools used | Output (to SessionContext) |
|---|---|---|---|
| `OrchestratorAgent` | State machine, routing | (composes others) | trace events |
| `DataFetcherAgent` | Ingest data | `CRMTool`, `MarketTool`, `LongTermMemory` | client_profile, transactions, market_context, historical_summary |
| `AnalyzerAgent` | Hybrid anomaly detection | `StatsTool`, `RulesEngine`, `LLMTool.explain` | anomalies |
| `HumanReviewer` | Keep / dismiss decisions | (3 impls behind one protocol) | hitl_decisions |
| `InsightAgent` | Synthesize advisory | `LLMTool.synthesize` | report |

### Three `HumanReviewer` implementations behind one Protocol

- **`AutoReviewer`** -- non-interactive, severity-threshold. Used in tests and CI.
- **`CLIReviewer`** -- terminal prompt (`--reviewer cli`).
- **`StreamlitReviewer`** -- UI form with pause/resume via `HITLPendingException`.

The orchestrator does not know which one it has -- that is polymorphism, and
it is the mechanism that lets the same core code drive CLI runs, UI runs, and
automated tests.

### Anomaly detection is hybrid in three layers

1. **Statistical** -- z-score on amount, IQR per category. Pure numpy.
2. **Rules** -- deterministic risk signals: large outflow vs net worth, new
   merchant clustering, off-hours transactions, cross-border high value.
   Rules are pluggable functions registered with `RulesEngine`.
3. **LLM explanation** -- the top N candidates get a natural-language
   explanation tying the anomaly to the client's profile. Capped at 5 to
   bound cost; the rest get a template explanation.

Each layer is independently testable. The LLM is the narrator, not the
detector -- this avoids the "LLM hallucinates anomalies" failure mode.

---

## Key Decisions & Trade-offs

| Decision | Alternative considered | Why this choice |
|---|---|---|
| Custom lightweight orchestrator | LangGraph / CrewAI | The rubric grades agent abstraction. A custom orchestrator makes the design visible in ~100 LOC; LangGraph would hide it behind framework abstractions. |
| JSON file long-term memory | SQLite / Postgres | Zero setup for reviewers; human-readable (`cat data/long_term_memory.json`). **Atomic writes** (write-temp-then-rename) guard against corruption mid-save. **History capped at 50 entries per client** to keep file size bounded. |
| Hybrid anomaly detection | Stats only / LLM only | Stats give numerical evidence; rules give domain risk signals; LLM gives natural-language framing. Each layer is independently testable. |
| Streamlit as a **pure presentation layer** | Streamlit holds business logic | Strict rule: `app/streamlit_app.py` only imports `WealthAdvisorApp`. The same core runs from CLI today and FastAPI tomorrow with zero core changes. |
| Provider abstraction (Mock / Groq / future Gemini / OpenAI) | Single hardcoded provider | Cost-aware, vendor-agnostic, free-tier-compatible, and **MockProvider guarantees the system runs anywhere without an API key**. |
| Pydantic structured output | Free-form LLM text | The downstream UI never sees malformed data; LLM JSON is validated and falls back to a template on parse failure (with `confidence_score` lowered to signal degradation). |
| `OrchestratorAgent` implements the same `Agent` protocol as workers | Orchestrator as plain function | Symmetry, testability, composability; matches the spec's "Orchestrator Agent" language. A higher-level orchestrator could wrap this one without special-casing. |
| Single-writer `SessionContext` field ownership | Shared mutable state | Each field is written by exactly one agent. Others read it. Eliminates ambiguous ownership and makes mental tracing trivial. |

See `docs/design.md` for the full design document with reasoning per choice.

---

## Error Handling

The system distinguishes recoverable from non-recoverable failures via the
exception hierarchy in `wealth_advisor/errors.py`:

```
WealthAdvisorError
├── ToolUnavailableError          (recoverable)
│   ├── LLMError
│   └── MarketDataUnavailable
├── DataUnavailableError          (non-recoverable -- session aborts)
│   └── ClientNotFoundError
├── InvalidInputError
└── HITLPendingException          (control flow, not an error)
```

### Fallback matrix

| Failure | Severity | Behavior |
|---|---|---|
| Unknown client | Fatal | `ClientNotFoundError`; session aborts cleanly |
| Market data unavailable | Recoverable | `market_context = None`; warning recorded; report still produced |
| LLM `explain` fails | Recoverable | Template explanation used (per-anomaly) |
| LLM `synthesize` fails | Recoverable | Skeleton report built from template + anomaly list; `confidence_score = 0.3` as a degradation signal |
| LTM `recall` fails | Recoverable | `historical_summary = None`, warning recorded |
| LTM `save` fails | Recoverable | Logged; session result not affected (the user already got their report) |

Recoverable failures **always**: log the event, append to `ctx.warnings`, and
reflect degradation in `report.confidence_score`. **There is no silent failure.**

---

## Logging & Observability

Two channels of observability:

1. **Logs** (stderr, human-readable; optional JSON file via `python-json-logger`)
2. **Trace in the final JSON output** -- `metadata.trace_summary` makes each
   run a single, self-contained audit artifact

Event names are dot-separated and machine-queryable:

```
session.start | session.end
agent.<name>.start | agent.<name>.complete
hitl.checkpoint.start | hitl.checkpoint.decisions | hitl.checkpoint.skipped
memory.ltm.save | memory.ltm.save_failed
```

Each log line carries `extra={"session_id": ..., "agent": ..., "event": ...}`
for downstream tools.

---

## Run Instructions

```bash
make install                 # creates .venv (Python 3.12) and installs deps
make run-cli                 # python -m wealth_advisor run --client C001
make run-cli-c002            # client with minimal anomalies (HITL skip path)
make run-cli-c003            # client with pre-populated long-term memory
make run-cli-interactive     # CLI HITL prompt instead of AutoReviewer
make run-ui                  # streamlit run app/streamlit_app.py
make test                    # pytest (26 tests)
```

### Demo client coverage

Each of the three committed sample clients demonstrates a distinct capability:

- **C001 (Pak Budi)** -- conservative retiree with planted anomalies of mixed
  severity. Demonstrates: full HITL flow, stats + rules + LLM all firing,
  cross-border high-value rule.
- **C002 (Sari Widyaningtyas)** -- aggressive young investor. Minimal anomalies.
  Demonstrates: HITL skip path when nothing material is flagged.
- **C003 (Andrew Wijaya)** -- mid-career family with **pre-populated LTM**.
  Demonstrates: `historical_summary` informing the report (`references_historical = true`).

---

## Sample Output

```jsonc
{
  "session_id": "s-20260519-203015",
  "client_id": "C001",
  "client_name": "Pak Budi",
  "generated_at": "2026-05-19T20:30:15",
  "report": {
    "executive_summary": "Material risks identified in recent transactions warrant client follow-up...",
    "top_concerns": [
      "Large outbound transfer relative to net worth",
      "Repeated transfers to unfamiliar merchant",
      "Off-hours transaction timing"
    ],
    "recommended_actions": [
      "Schedule a call with the client this week to confirm context",
      "Review whether transfers reflect a planned lifestyle change",
      "Re-evaluate risk profile if pattern persists"
    ],
    "overall_risk_level": "medium",
    "confidence_score": 0.65,
    "references_historical": false
  },
  "anomalies": [
    {
      "id": "a-7f3c",
      "transaction_id": "txn-1012",
      "type": "hybrid",
      "detector": "zscore_amount + rule:large_outflow + rule:cross_border_high_value",
      "score": 0.92,
      "severity": "high",
      "explanation": "...",
      "decision": "keep"
    }
  ],
  "metadata": {
    "agents_executed": ["analyzer", "data_fetcher", "insight", "orchestrator"],
    "llm_provider_used": "mock",
    "warnings": [],
    "hitl_triggered": true,
    "trace_summary": [
      {"t": "+0ms", "agent": "orchestrator", "event": "session.start"},
      {"t": "+3ms", "agent": "data_fetcher", "event": "agent.data_fetcher.complete"},
      {"t": "+9ms", "agent": "orchestrator", "event": "hitl.checkpoint.start"}
    ]
  }
}
```

---

## Project Structure

```
wealth-advisor-agent/
├── wealth_advisor/             # Core package (zero UI dependencies)
│   ├── agents/                 # OrchestratorAgent + 3 worker agents
│   │   ├── base.py             #   Agent protocol
│   │   ├── orchestrator.py     #   state machine
│   │   ├── data_fetcher.py
│   │   ├── analyzer.py
│   │   └── insight.py
│   ├── tools/                  # Tool abstraction layer
│   │   ├── crm.py
│   │   ├── market.py
│   │   ├── stats.py
│   │   ├── rules.py
│   │   └── llm.py              #   LLMProvider Protocol + Mock + Groq
│   ├── memory/
│   │   └── long_term.py        #   JsonLongTermMemory (atomic writes)
│   ├── reviewers/              # 3 HumanReviewer implementations
│   │   ├── auto_reviewer.py
│   │   ├── cli_reviewer.py
│   │   └── streamlit_reviewer.py
│   ├── app.py                  # WealthAdvisorApp composition root
│   ├── cli.py                  # CLI runner
│   ├── models.py               # pydantic models + SessionContext
│   ├── errors.py               # exception hierarchy
│   ├── hitl.py                 # HumanReviewer protocol
│   └── logging_config.py
├── app/
│   └── streamlit_app.py        # Presentation only -- zero business logic
├── data/                       # Mock fixtures (3 demo clients)
│   ├── clients.json
│   ├── transactions.json
│   ├── market_context.json
│   └── long_term_memory.json
├── tests/                      # 26 tests on critical paths
│   ├── test_stats.py
│   ├── test_rules.py
│   ├── test_tools.py
│   ├── test_long_term_memory.py
│   ├── test_orchestrator_integration.py
│   └── test_error_handling.py
├── docs/
│   └── design.md               # Full design document (architecture, decisions)
├── Makefile
├── pyproject.toml
└── .env.example
```

---

## Assumptions

- The assignment allows mock data and APIs.
- Single user, single session at a time. No concurrency or authentication.
- "Anomaly" is defined operationally by the layered detection taxonomy in
  `analyzer.py`. Thresholds are domain heuristics, tunable per rule.
- The three sample clients are designed for demonstration coverage, not
  realism.
- Reviewers may or may not have an LLM API key. The system must run with the
  Mock provider out of the box.

---

## Testing

26 tests focusing on critical paths:

```
tests/test_stats.py                       4 tests  (z-score, IQR, edge cases)
tests/test_rules.py                       5 tests  (each default rule)
tests/test_tools.py                       5 tests  (CRM, Market, missing files)
tests/test_long_term_memory.py            5 tests  (recall, save, history cap)
tests/test_orchestrator_integration.py    4 tests  (3 clients + trace shape)
tests/test_error_handling.py              3 tests  (unknown client, LLM fail, no market)
```

Skipped intentionally:
- **Streamlit UI tests** -- manual smoke testing chosen over heavyweight UI test setup.
- **Real LLM provider tests** -- would be flaky and require API spend in CI.
- **Performance / load** -- out of scope for take-home.

---

## What's Out of Scope (Future Work)

- Authentication, multi-user, multi-tenant
- Real CRM / market data integration
- Vector database for semantic LTM recall (`recall("similar past anomalies")`)
- Distributed tracing (OpenTelemetry, Prometheus, Sentry)
- Streaming output, async I/O
- LLM evaluation framework (eval datasets, A/B testing prompts, regression suite)
- Backtesting / threshold tuning for anomaly rules from historical data
- LLM cost dashboard and budget guards
- FastAPI HTTP service (the core is ready for it -- the wrapper is a few hours' work)

The design document at `docs/design.md` enumerates these and explains why each
is deliberate scope rather than oversight.
