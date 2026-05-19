# Wealth Advisor Agent

A multi-agent system that helps a wealth advisor review a client's recent
financial activity. The system **investigates autonomously using tools**,
**pauses for human review** of any anomalies it finds, then **synthesizes a
structured advisory report**.

Built as a take-home assignment for an AI Engineer (Agent Systems) role.

---

## Quick Start (60 seconds)

```bash
# 1. install (creates .venv with Python 3.12 and pulls deps)
make install

# 2. open the chat UI -- this is the intended user experience
make run-ui

# 3. (optional) drive from CLI instead
make run-cli

# 4. run tests
make test
```

The system **runs out of the box with no API keys** -- a deterministic
`MockProvider` simulates the agent's tool-calling investigation. For richer,
genuinely model-driven behavior set a Groq key (free tier):

```bash
export GROQ_API_KEY="..."   # free tier, Llama-3.3-70b function-calling
```

The Mock provider follows a plausible investigation script, so the visible
agent behavior is similar; the Groq path gives non-deterministic
agent reasoning that the reviewer can probe with edge cases.

---

## What it does (intended user flow)

The user is a **wealth advisor**. They talk to the AI like a colleague:

```
🧠 AI:       Hi 👋  Which client would you like to analyze?
                  C001 (Alex Chen), C002 (Sarah Johnson), or C003 (Robert Williams)?

👤 Advisor:  Analyze Alex Chen

🧠 AI:       Starting analysis for Alex Chen. Running data ingest, then the
             AnalyzerAgent will investigate using its tools...
             ✅ Investigation complete. The AnalyzerAgent autonomously called these
             tools: calculate_zscore_outliers, calculate_iqr_outliers, evaluate_rules,
             check_historical_context. No prior history.
             Found 2 potential anomalies. Let me walk you through each one.

🧠 AI:       Item 1/2 — 🔴 zscore_amount + rule:cross_border_high_value
             (severity: high, score: 0.92, txn: txn-1012)
             Cross-border transaction ($22,000) to SG, above the $10k KYC threshold...
             Should I keep this for the report or dismiss it?

👤 Advisor:  keep

🧠 AI:       Keep recorded. Item 2/2 — 🟡 iqr_per_category
             ...
             Should I keep this for the report or dismiss it?

👤 Advisor:  dismiss

🧠 AI:       Dismiss recorded. All items reviewed.
🧠 AI:       ✍️ Advisory report drafted. You kept 1, dismissed 1.
             [Risk: 🟡 MEDIUM | Confidence: 0.65 | Uses history: no]
             Executive Summary: ...
             Top Concerns: ... | Recommended Actions: ...
             Anything else? Ask a follow-up, or type "new" to switch clients.

👤 Advisor:  Why was the Singapore wire flagged so high?

🧠 AI:       The wire was flagged by two independent detectors — z-score (amount
             was 4.2σ above Alex's normal spending) AND the cross-border high-value
             rule ($22k > $10k KYC threshold). Either alone would warrant attention;
             both firing together is why severity is HIGH...
```

Free-form text both ways. The advisor can ask **any follow-up** about the
session — the AI answers using an LLM grounded in the session context (and
falls back to a templated answer if no API key is set).

---

## The Three Demo Clients

| ID | Name | Tier | What it demonstrates |
|---|---|---|---|
| **C001** | Alex Chen (34, software engineer, $320k NW) | 🆕 New client | No prior history. Single $22k wire to Singapore triggers cross-border + statistical anomaly. |
| **C002** | Sarah Johnson (47, marketing director, $680k NW) | 📅 Few weeks | 2 prior sessions in LTM. Routine spending + one large investment transfer. |
| **C003** | Robert Williams (61, retired physician, $1.45M NW) | 📚 Long-time | 5 prior sessions in LTM. Recurring "Greenwood Living" transfers (assisted-living facility for spouse) and one large car purchase. **Historical context informs the report.** |

Each tier exercises a different LTM path. Pick any in the UI sidebar.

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
          │    ANALYZE       │  AnalyzerAgent  (ReAct loop)
          │  LLM chooses     │  LLM decides which tools to call,
          │  which tools     │  in what order, with what args.
          │  and when to     │  Tools: calculate_zscore_outliers,
          │  stop            │         calculate_iqr_outliers,
          │                  │         evaluate_rules,
          │                  │         check_historical_context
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

The Orchestrator's branching on `anomaly_count > 0` is the **explicit routing
decision** that distinguishes this from a linear pipeline.

### Hub-and-spoke agent organization

Worker agents never call each other. All communication flows through the
Orchestrator via a shared `SessionContext` (the "folder" passed between
agents). Inter-agent races are impossible by design.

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
              │        │ │ (ReAct)│ │       │ │        │
              └────────┘ └────────┘ └───────┘ └────────┘
```

### AnalyzerAgent is a real LLM-driven agent

This is where "agent system" earns its name. The Analyzer:

1. Receives the client context and a **list of tool function-call schemas**
   (`calculate_zscore_outliers`, `calculate_iqr_outliers`, `evaluate_rules`,
   `check_historical_context`).
2. Calls the LLM with this system prompt: *"You are a financial anomaly
   detective. Use these tools to investigate. Stop when you have enough signal."*
3. The LLM responds with **`tool_calls`** -- it chose a tool and arguments.
4. The agent executes the tool, returns the result back as a `tool` message.
5. The LLM responds again, possibly with another tool call.
6. Loop continues until the LLM produces a final natural-language summary
   instead of a tool call. Bounded by `MAX_REACT_TURNS = 8` for safety.
7. Raw tool outputs are then **deterministically structured** into `Anomaly`
   objects. The LLM does not produce the `Anomaly` schema directly -- it
   investigates; the tools produce signals; code shapes them into structured
   output.

This separation means the LLM has **real agency** in choosing what to
investigate (a reviewer can probe by changing the client data and watching
the agent reason differently) **without** the risk of the LLM hallucinating
structured anomaly objects.

If no LLM is configured, the agent **falls back to a deterministic path**
that runs all detectors once. The system never breaks.

### Layered architecture

```
┌──────────────────────────────────────────────────┐
│  PRESENTATION         app/streamlit_app.py       │
├──────────────────────────────────────────────────┤
│  APPLICATION          WealthAdvisorApp, cli.py   │
├──────────────────────────────────────────────────┤
│  AGENT                Orchestrator, DataFetcher, │
│                       Analyzer (ReAct), Insight  │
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

Dependencies flow downward only. Streamlit imports `WealthAdvisorApp`;
`WealthAdvisorApp` must not import Streamlit. Agents may use tools; tools
must not know about agents. This is the **hexagonal / ports-and-adapters**
pattern, and it is the single mechanism that lets the same backend power
the chat UI today and a FastAPI service tomorrow.

---

## Agent Interactions

| Agent | Role | Tools used | Output (to SessionContext) |
|---|---|---|---|
| `OrchestratorAgent` | State machine, routing | (composes others) | trace events |
| `DataFetcherAgent` | Ingest data | `CRMTool`, `MarketTool`, `LongTermMemory` | client_profile, transactions, market_context, historical_summary |
| `AnalyzerAgent` | **LLM-driven investigation** | LLM tool-calling over `StatsTool`, `RulesEngine`, history | anomalies |
| `HumanReviewer` | Keep / dismiss decisions | (3 impls behind one Protocol) | hitl_decisions |
| `InsightAgent` | Synthesize advisory | `LLMTool.synthesize` | report |

### Three `HumanReviewer` implementations behind one Protocol

- **`AutoReviewer`** -- non-interactive, severity-threshold. Used in tests and CI.
- **`CLIReviewer`** -- terminal prompt (`--reviewer cli`).
- **`StreamlitReviewer`** -- chat UI with inline keep/dismiss buttons. Pauses
  the orchestrator via `HITLPendingException`, which the UI catches and resumes
  on form submission.

### LLM Provider Abstraction

```python
class LLMProvider(Protocol):
    def complete(self, prompt: str, **kwargs) -> str: ...
    def chat_with_tools(self, messages, tools, **kwargs) -> ChatMessage: ...

# Implementations
MockProvider   # deterministic script, no API key needed
GroqProvider   # real function calling via Groq's free-tier Llama-3.3
```

The MockProvider is **not** a stub -- it follows a hardcoded investigation
script that mirrors what a real LLM agent would plausibly do. This means a
reviewer without an API key still sees the agent flow (tool selection,
ordering, reasoning summary), just deterministically.

---

## Key Decisions & Trade-offs

| Decision | Alternative considered | Why this choice |
|---|---|---|
| **AnalyzerAgent as a real ReAct agent with tool calling** | Hardcoded pipeline that calls every detector | A pipeline labeled "agent" is cosplay. Real agency means the LLM decides what to investigate. This is what the rubric is testing. |
| Custom lightweight orchestrator | LangGraph / CrewAI | The rubric grades agent abstraction. A custom orchestrator makes the design visible in ~100 LOC; LangGraph would hide it behind framework abstractions. |
| Real chatbot UI (free-form text both ways, one-by-one conversational HITL, follow-up Q&A) | Dashboard with buttons | The advisor talks to the AI as they would a colleague. Conversational HITL feels natural; follow-up Q&A lets the reviewer probe the agent with arbitrary questions. Tool-call traces are still visible in the expander on each report. |
| Split-resume orchestrator (`run_pre_hitl` + `run_post_hitl`) | Single `run()` + exception-based HITL | The chatbot interleaves HITL across multiple chat turns. Splitting the orchestrator makes the pause natural rather than via control-flow exceptions. The CLI still uses the single-shot `run()`. |
| JSON file long-term memory | SQLite / Postgres | Zero setup for reviewers; human-readable (`cat data/long_term_memory.json`). Atomic writes (write-temp-then-rename) guard against corruption mid-save. History capped at 50 entries. |
| Hybrid anomaly signal (stats + rules + LLM agent) | Stats only / LLM only | Stats give numerical evidence; rules give domain risk signals; the LLM provides the **investigation strategy**. Each is independently testable. |
| Streamlit as a **pure presentation layer** | Streamlit holds business logic | Strict rule: `app/streamlit_app.py` only imports `WealthAdvisorApp`. The same core runs from CLI today and FastAPI tomorrow with zero core changes. |
| Provider abstraction (Mock + Groq, slots for Gemini/OpenAI) | Single hardcoded provider | Cost-aware, vendor-agnostic, free-tier-compatible; the **MockProvider guarantees the system runs anywhere without an API key**. |
| Pydantic structured output for the advisory report | Free-form LLM text | The downstream UI never sees malformed data; LLM JSON is validated and falls back to a template on parse failure (with `confidence_score` lowered to signal degradation). |
| `OrchestratorAgent` implements the same `Agent` protocol as workers | Orchestrator as plain function | Symmetry, testability, composability; matches the spec's "Orchestrator Agent" language. |
| Single-writer `SessionContext` field ownership | Shared mutable state | Each field is written by exactly one agent. Others read it. Eliminates ambiguous ownership and makes mental tracing trivial. |
| LLM produces investigation strategy, tools produce data, code composes Anomaly objects | LLM produces structured Anomaly directly | Reliability. The LLM does what LLMs are good at (reasoning, prose); the structured data shape is enforced by code (zero hallucination risk). |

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
| **LLM ReAct loop fails** (any turn) | Recoverable | Falls back to deterministic detection path; warning recorded |
| LLM `synthesize` fails | Recoverable | Skeleton report built from template + anomaly list; `confidence_score = 0.3` as a degradation signal |
| LTM `recall` fails | Recoverable | `historical_summary = None`, warning |
| LTM `save` fails | Recoverable | Logged; session result not affected |
| Max ReAct turns reached | Recoverable | Agent stops investigating; uses tool outputs collected so far |

Recoverable failures **always**: log the event, append to `ctx.warnings`, and
reflect degradation in `report.confidence_score`. **There is no silent failure.**

---

## Logging & Observability

Two channels of observability:

1. **Logs** (stderr, human-readable; optional JSON file via `python-json-logger`)
2. **Trace in the final JSON output** -- `metadata.trace_summary` makes each
   run a single self-contained audit artifact. Tool calls appear as
   `tool.<tool_name>.call` events with the chosen arguments.

Event names are dot-separated and machine-queryable:

```
session.start | session.end
agent.<name>.start | agent.<name>.complete | agent.analyzer.reasoning
tool.<tool_name>.call           # NEW: each ReAct tool invocation
hitl.checkpoint.start | hitl.checkpoint.decisions | hitl.checkpoint.skipped
memory.ltm.save | memory.ltm.save_failed
```

---

## Run Instructions

```bash
make install                 # creates .venv (Python 3.12) and installs deps
make run-ui                  # streamlit run app/streamlit_app.py  (intended UX)
make run-cli                 # python -m wealth_advisor run --client C001
make run-cli-c002            # few-weeks client (some LTM history)
make run-cli-c003            # long-time client (5 prior sessions)
make run-cli-interactive     # CLI HITL prompt instead of AutoReviewer
make test                    # pytest  (26 tests)
```

---

## Sample Output

```jsonc
{
  "session_id": "s-20260519-203015",
  "client_id": "C001",
  "client_name": "Alex Chen",
  "report": {
    "executive_summary": "Material risks identified...",
    "top_concerns": [
      "Cross-border transfer above KYC threshold ($22,000 wire to Singapore)",
      "Multiple statistical outliers in transaction amount",
      "Off-hours transaction timing"
    ],
    "recommended_actions": [
      "Schedule a call to confirm the Singapore wire context",
      "Verify whether this reflects a planned lifestyle change",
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
      "detector": "zscore_amount + rule:cross_border_high_value",
      "score": 0.92,
      "severity": "high",
      "explanation": "Cross-border transaction ($22,000) to SG, above the $10k KYC scrutiny threshold.",
      "decision": "keep"
    }
  ],
  "metadata": {
    "agents_executed": ["analyzer", "data_fetcher", "insight", "orchestrator"],
    "llm_provider_used": "mock",
    "warnings": [],
    "hitl_triggered": true,
    "trace_summary": [
      {"t": "+0ms",  "agent": "orchestrator",  "event": "session.start"},
      {"t": "+3ms",  "agent": "data_fetcher",  "event": "agent.data_fetcher.complete"},
      {"t": "+5ms",  "agent": "analyzer",      "event": "tool.calculate_zscore_outliers.call"},
      {"t": "+6ms",  "agent": "analyzer",      "event": "tool.calculate_iqr_outliers.call"},
      {"t": "+7ms",  "agent": "analyzer",      "event": "tool.evaluate_rules.call"},
      {"t": "+8ms",  "agent": "analyzer",      "event": "tool.check_historical_context.call"},
      {"t": "+9ms",  "agent": "analyzer",      "event": "agent.analyzer.reasoning"},
      {"t": "+9ms",  "agent": "orchestrator",  "event": "hitl.checkpoint.start"}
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
│   │   ├── analyzer.py         #   ReAct loop with tool calling
│   │   └── insight.py
│   ├── tools/
│   │   ├── crm.py
│   │   ├── market.py
│   │   ├── stats.py
│   │   ├── rules.py
│   │   └── llm.py              #   LLMProvider Protocol + Mock + Groq + chat_with_tools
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
│   └── streamlit_app.py        # Presentation only -- chat-style timeline
├── data/                       # Mock fixtures (3 US demo clients)
├── tests/                      # 26 tests on critical paths
├── docs/
│   └── design.md               # Full design document
├── Makefile
├── pyproject.toml
└── .env.example
```

---

## Assumptions

- The assignment allows mock data and APIs.
- The user is a wealth advisor (human), and the system is their AI assistant.
- Single user, single session at a time. No concurrency or authentication.
- "Anomaly" is defined operationally by the layered detection taxonomy
  available to the AnalyzerAgent. Thresholds are tunable per rule.
- Three sample clients are designed for demonstration coverage (new client,
  few-weeks client, long-time client with rich history).
- Reviewers may or may not have an LLM API key. The system must run with the
  Mock provider out of the box.

---

## Testing

26 tests focusing on critical paths:

```
tests/test_stats.py                       4 tests
tests/test_rules.py                       5 tests
tests/test_tools.py                       5 tests  (CRM, Market, missing files)
tests/test_long_term_memory.py            5 tests  (recall, save, atomic, cap)
tests/test_orchestrator_integration.py    4 tests  (3 clients end-to-end)
tests/test_error_handling.py              3 tests  (unknown client, LLM fail, no market)
```

Intentionally skipped:
- **Streamlit UI tests** -- manual smoke testing chosen.
- **Real LLM provider tests** -- flaky in CI; manual verification with Groq.
- **Performance / load** -- out of scope for take-home.

---

## What's Out of Scope (Future Work)

- Authentication, multi-user, multi-tenant
- Real CRM / market data integration
- Vector database for semantic LTM recall
- Distributed tracing (OpenTelemetry, Prometheus, Sentry)
- Streaming output, async I/O
- LLM evaluation framework (eval datasets, A/B testing prompts)
- Backtesting / threshold tuning for anomaly rules
- LLM cost dashboard and budget guards
- FastAPI HTTP service (the core is ready for it -- the wrapper is a few hours)
- Free-form chat input (currently the user picks a client and converses via HITL form only)

These are listed under "Out of Scope" in `docs/design.md` and explain why each
is deliberate scope rather than oversight.
