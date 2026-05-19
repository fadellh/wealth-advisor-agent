# Wealth Advisor Agent

A **compliance-first multi-agent system** for wealth management firms. The
system investigates a client's recent activity, looks up the relevant firm
policy for each finding, pauses for **supervised review by a compliance
officer**, and produces an **audit-ready advisory record**.

Built as a take-home assignment for an AI Engineer (Agent Systems) role.

> **Design alignment:** Acumen Strategy sells four products to wealth
> management firms — **Glynac** (compliance-first AI workspace),
> **Tollbooth** (options automation), **Sylvan** (real estate income
> platform), and **CWMU** (professional education). This take-home most
> closely mirrors **Glynac** — specifically its Compliance Monitor / Risk
> Alerting / supervised-AI components. The other three products are
> out of scope. Glynac itself is dual-purpose (advisors for daily
> workflow, compliance officers for supervisory review); my system
> implements the advisor lens primarily, with the audit trail naturally
> serving the compliance lens as well.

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

The system **runs out of the box with no API keys** — a deterministic
`MockProvider` simulates the agent's tool-calling investigation. For live,
genuinely model-driven behavior set a Groq key (free tier):

```bash
export GROQ_API_KEY="..."   # free tier, Llama-3.3-70b function-calling
```

---

## Intended User & Workflow

**Primary user — the wealth advisor.** Per the assignment brief
("Wealth Advisor Assistant"), the user is a wealth advisor at a wealth
management firm. They typically manage 20–50 client relationships and
cannot personally watch every transaction. This system is their **morning
pre-screen**: an AI investigator that reviews each client's recent activity
and surfaces items worth discussing on the next call (e.g. *"Alex Chen
just wired $22k to Singapore — is that expected? Worth confirming"*). The
advisor decides whether to **Flag** each item for client follow-up or
**Dismiss** it.

**Secondary user — the firm's compliance officer.** The same audit trail
(`data/long_term_memory.json` + `metadata.trace_summary` in each output)
serves the compliance team's supervisory review. The advisor's decisions
become the compliance team's audit artifact. Same data, different lens.

This dual-persona design mirrors how Acumen Strategy's **Glynac** product
positions itself — supervised AI for wealth management firms, used by both
advisors (client-facing) and compliance officers (supervisory). The
assignment scope is the advisor's view; the compliance lens is a
straightforward extension that the architecture already supports.

A typical session, from the chat UI:

```
🧠 AI:        Hi 👋  Which client would you like to review?
              C001 (Alex Chen), C002 (Sarah Johnson), or C003 (Robert Williams)?

👤 Officer:   Analyze Alex Chen

🧠 AI:        Starting compliance review for Alex Chen. Running data ingest,
              then the Compliance Investigator agent will work the case using
              its tools.

🧠 AI:        ✅ Investigation complete. The agent autonomously called:
              calculate_zscore_outliers, calculate_iqr_outliers, evaluate_rules,
              check_historical_context, lookup_firm_policy.

              Found 3 items for supervisory review. Let me walk you through
              each one.

🧠 AI:        Item 1/3 — 🔴 zscore_amount + rule:cross_border_high_value
              (severity: high, txn: txn-1012)

              Cross-border transfer ($22,000) to SG, above the $10k KYC
              scrutiny threshold. Cited policy: Firm Policy 4.2 — outbound
              wires >$10k to non-US beneficiaries require enhanced KYC and
              supervisor sign-off (Title 31 CFR §1023).

              Should I **keep** for the audit record or **dismiss**?

👤 Officer:   What other transactions does Alex have to Singapore?

🧠 AI:        [free-form Q&A grounded in session context]
              Based on this batch, txn-1012 is the only Singapore-bound wire.
              No historical context (client is new). The advisor should
              confirm beneficiary KYC before release.

              Back to the review — keep or dismiss?

👤 Officer:   keep

🧠 AI:        Got it. Item 2/3 — 🟡 ...
```

Free-form text both ways. The compliance officer can ask **any follow-up**
during review or after the report is drafted — the AI answers using an LLM
grounded in the session's data lineage.

---

## The Three Demo Clients

| ID | Name | Tier | What it demonstrates |
|---|---|---|---|
| **C001** | Alex Chen (34, software engineer, $320k NW) | 🆕 New client | No prior history. Single $22k wire to Singapore triggers cross-border + statistical anomaly. Policy lookup cites Firm Policy 4.2 (cross-border wires). |
| **C002** | Sarah Johnson (47, marketing director, $680k NW) | 📅 Few weeks | 2 prior sessions on record. Routine spending + one large investment transfer. |
| **C003** | Robert Williams (61, retired physician, $1.45M NW) | 📚 Long-time | 5 prior sessions on record. Recurring "Greenwood Living" transfers (assisted-living facility for spouse) and one $45k luxury car purchase. **Historical context informs the supervisory record.** |

Each tier exercises a different long-term-memory path. Pick any in the
sidebar.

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
          ┌────────────────────────────┐
          │   COMPLIANCE INVESTIGATE   │  AnalyzerAgent (ReAct loop)
          │   LLM autonomously calls   │  Tools available:
          │   investigation tools and  │   - calculate_zscore_outliers
          │   policy lookups, then     │   - calculate_iqr_outliers
          │   summarizes for review    │   - evaluate_rules
          │                            │   - check_historical_context
          │                            │   - lookup_firm_policy
          └────────────┬───────────────┘
                       │
                anomaly_count > 0 ?
                  /            \
               yes              no
                │                \
                v                 │
   ┌──────────────────────────┐    │
   │  SUPERVISED REVIEW       │    │     <- "supervised AI" pattern
   │  HumanReviewer protocol  │    │
   │  keep / dismiss per item │    │
   │  with full audit trail   │    │
   └────────────┬─────────────┘    │
                └────────┬─────────┘
                         v
                ┌──────────────────┐
                │     SYNTHESIZE   │  InsightAgent (LLMTool.synthesize)
                │  Audit-ready     │
                │  advisory record │
                └────────┬─────────┘
                         v
                ┌──────────────────┐
                │  AUDIT TRAIL     │  Orchestrator (LongTermMemory.save)
                │   PERSIST        │
                └────────┬─────────┘
                         v
                       END
```

The Orchestrator's branching on `anomaly_count > 0` is the **explicit
routing decision** that distinguishes this from a linear pipeline. When
there is nothing to review, the supervised-review step is skipped (and the
trace records `hitl.checkpoint.skipped`).

### Hub-and-spoke agent organization

Worker agents never call each other. All communication flows through the
Orchestrator via a shared `SessionContext` (the "audit folder" passed
between agents). Inter-agent races are impossible by design.

```
                  ┌──────────────────────────┐
                  │   OrchestratorAgent      │
                  │  (state machine + DI)    │
                  └─┬───┬──────┬─────┬───────┘
                    │   │      │     │
              dispatch  │     ask    dispatch
                    │   │   review   │
                    v   v      v     v
              ┌────────┐ ┌────────┐ ┌───────────┐ ┌────────┐
              │ Data   │ │Analyzer│ │Compliance │ │Insight │
              │Fetcher │ │ Agent  │ │ Officer   │ │ Agent  │
              │        │ │(ReAct) │ │ (human)   │ │        │
              └────────┘ └────────┘ └───────────┘ └────────┘
```

### AnalyzerAgent is a real LLM-driven compliance investigator

This is the agent that exercises **real agency**. It is the one a reviewer
should probe to evaluate "is this a real agent system?".

1. Receives the client context + a **list of tool function-call schemas**:
   `calculate_zscore_outliers`, `calculate_iqr_outliers`, `evaluate_rules`,
   `check_historical_context`, `lookup_firm_policy`.
2. Operates with this system prompt: _"You are an AI compliance investigator
   working alongside a compliance officer at a wealth management firm…
   You operate under a 'supervised AI' model: every finding you produce
   will be reviewed by a human compliance officer before it becomes part of
   the firm's record."_
3. The LLM responds with `tool_calls` — it chose a tool and arguments.
4. Each tool result is fed back as a `role=tool` message and the loop
   continues until the LLM produces a final natural-language summary
   instead of a tool call. Bounded by `MAX_REACT_TURNS = 8`.
5. Raw tool outputs are **deterministically structured** into `Anomaly`
   objects. The LLM does not produce the `Anomaly` schema directly — it
   investigates, tools produce signals, and code shapes them.
6. Policy lookups attach the cited firm-rule snippet to the finding, so the
   compliance officer reviewing it sees the policy ground.

This separation gives the LLM **real agency in choosing strategy** (a
reviewer can probe by changing the client data and watching the agent reason
differently) while keeping structured output **never malformed** (the
schema is enforced by code).

If no LLM is configured, the agent **falls back to a deterministic
investigation** that runs every detector. The system never breaks.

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
│                       LLM, FirmPolicy            │
├──────────────────────────────────────────────────┤
│  MEMORY               SessionContext (STM),      │
│                       JsonLongTermMemory (LTM    │
│                       used as the audit trail)   │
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

**Agents depend on Protocols, not concrete tools.** Every tool category is
fronted by a `typing.Protocol` in `wealth_advisor/tools/interfaces.py`
(`CRMProtocol`, `MarketProtocol`, `StatsProtocol`, `RulesProtocol`,
`PolicyProtocol`, `LongTermMemoryProtocol`, `ReportSynthesizerProtocol`) plus
`LLMProvider` in `tools/llm.py`. Agent constructors type-hint against these
Protocols, never against the concrete implementation. PEP 544 structural
typing means concrete tools satisfy a Protocol by shape, without inheritance
— so `JsonCRMTool` can be swapped for `SalesforceCRMTool` with no agent code
change. This is the assignment's *"Tool Usage Abstraction"* requirement
satisfied literally.

---

## Agent Interactions

| Agent | Role | Tools used | Output (to SessionContext) |
|---|---|---|---|
| `OrchestratorAgent` | State machine, routing | (composes others) | trace events |
| `DataFetcherAgent` | Ingest client data | `CRMTool`, `MarketTool`, `LongTermMemory` | client_profile, transactions, market_context, historical_summary |
| `AnalyzerAgent` | **LLM-driven compliance investigation** | LLM tool-calling over `StatsTool`, `RulesEngine`, `FirmPolicyTool`, historical context | anomalies |
| `HumanReviewer` | Supervisory keep/dismiss decisions | 3 implementations behind one Protocol | hitl_decisions |
| `InsightAgent` | Synthesize the audit-ready record | `LLMTool.synthesize` | report |

### Three `HumanReviewer` implementations behind one Protocol

- **`AutoReviewer`** — non-interactive, severity-threshold. Used in tests and CI.
- **`CLIReviewer`** — terminal prompt (`--reviewer cli`).
- **`StreamlitReviewer`** — chat UI with **conversational one-by-one
  review**. The compliance officer can ask the AI questions mid-review
  (the agent answers via LLM, then re-asks for the decision).

### LLM Provider Abstraction

```python
class LLMProvider(Protocol):
    def complete(self, prompt: str, **kwargs) -> str: ...
    def chat_with_tools(self, messages, tools, **kwargs) -> ChatMessage: ...

# Implementations
MockProvider   # deterministic script, no API key needed
GroqProvider   # real function calling via Groq's free-tier Llama-3.3
```

The `MockProvider` is **not** a stub — it follows a hardcoded investigation
script that mirrors what a real LLM compliance investigator would plausibly
do. Reviewers without an API key still see the agent flow (tool selection,
ordering, policy lookup, reasoning summary), just deterministically. With a
`GROQ_API_KEY` the agent's investigation becomes genuinely
non-deterministic and probeable.

---

## Why "Supervised AI" Matters Here

In regulated wealth management, AI cannot make final compliance decisions
autonomously. **SEC and FINRA require human supervision** of any
flagging/decisioning workflow that touches client records. The "supervised
AI" pattern is:

1. AI investigates and surfaces candidates for review.
2. A human compliance officer reviews each one and decides keep / dismiss.
3. The decision is recorded with full lineage (who, when, why) for audit.

This system is structured around that pattern end-to-end:

- The HITL checkpoint is a first-class node in the orchestrator state machine
  (not a UI bolt-on).
- Three reviewer implementations (Auto / CLI / Streamlit) all return
  `AnomalyDecision` objects with a `reviewer` attribution field.
- Dismissed items remain in `hitl_decisions` (the audit record) even though
  they are removed from the final advisory report — so a regulator can see
  what was reviewed and what was suppressed.
- Every step is recorded in `ctx.trace` and surfaced in
  `metadata.trace_summary` of the final JSON output. This is the data
  lineage requirement under SEC books-and-records expectations.

---

## Key Decisions & Trade-offs

| Decision | Alternative considered | Why this choice |
|---|---|---|
| **AnalyzerAgent as a real ReAct agent with tool calling** | Hardcoded pipeline labeled "agent" | A pipeline labeled "agent" is cosplay. Real agency means the LLM decides what to investigate. This is what supervised-AI products like Glynac do. |
| **HITL checkpoint as a first-class state machine node** | Optional / bolt-on form | Supervised AI is a regulatory requirement here, not a UX nice-to-have. Modeling it as a node makes the pattern explicit and the audit trail uniform. |
| `FirmPolicyTool` available to the agent | Generic LLM reasoning only | A real compliance investigator cites firm policy + regulatory rule. Letting the agent call a policy lookup tool grounds each finding in a citable source — the same pattern as a Knowledge Agent in production compliance products. |
| Custom lightweight orchestrator | LangGraph / CrewAI | The rubric grades agent abstraction. A custom orchestrator makes the design visible in ~100 LOC; a framework would hide it. |
| Chatbot UI with conversational HITL | Dashboard with buttons | The compliance officer should talk to the AI as they would a junior reviewer. The intent router falls through to LLM Q&A if the officer's input isn't a clear keep/dismiss — supervised AI must not feel rigid. |
| Split-resume orchestrator (`run_pre_hitl` + `run_post_hitl`) | Single `run()` + exception-based pause | The chatbot interleaves HITL across chat turns. Splitting the orchestrator makes the pause natural rather than control-flow via exceptions. CLI still uses the single-shot `run()`. |
| JSON file long-term memory **used as the audit trail** | SQLite / Postgres | Zero setup for reviewers; human-readable (`cat data/long_term_memory.json`). Atomic writes (write-temp-then-rename) guard against corruption mid-save. History capped at 50 entries. **For production this would be append-only WORM storage per SEC 17a-4 — sketched as future work.** |
| Hybrid risk signal (stats + rules + LLM agent + policy lookup) | Stats only / LLM only | Stats give numerical evidence; rules give domain risk signals; the LLM provides investigation **strategy**; policy lookup provides **citable grounding**. Each is independently testable. |
| Streamlit as a **pure presentation layer** | Streamlit holds business logic | Strict rule: `app/streamlit_app.py` only imports `WealthAdvisorApp`. The same core runs from CLI today and FastAPI tomorrow with zero core changes. |
| Provider abstraction (Mock + Groq, slots for Gemini/OpenAI) | Single hardcoded provider | Cost-aware, vendor-agnostic; the **MockProvider guarantees the system runs anywhere without an API key**. In regulated finance, vendor flexibility is a real concern. |
| Pydantic structured output for the advisory record | Free-form LLM text | The downstream UI never sees malformed data; LLM JSON is validated and falls back to a template on parse failure (with `confidence_score = 0.3` as a degradation signal). |
| `OrchestratorAgent` implements the same `Agent` protocol as workers | Orchestrator as plain function | Symmetry, testability, composability; matches the spec's "Orchestrator Agent" language. |
| Single-writer `SessionContext` field ownership | Shared mutable state | Each field is written by exactly one agent. Others read it. Eliminates ambiguous ownership and makes mental tracing trivial. |
| LLM produces investigation strategy, tools produce data, code composes Anomaly objects | LLM produces structured Anomaly directly | Reliability. The LLM does what LLMs are good at (reasoning, prose); the structured data shape is enforced by code (zero hallucination risk). |
| Deterministic `Anomaly.id` (derived from `transaction_id`) | Random UUIDs | The chatbot UI re-runs the orchestrator across HITL pause/resume; the IDs must be stable across runs so keep/dismiss decisions match. |

See `docs/design.md` for the full design document.

### Why mock APIs (and one real one)

The assignment explicitly permits mock data and APIs. The choice between
mock and real backends was made **per tool**, not globally:

| Tool category | Backend chosen | Reasoning |
|---|---|---|
| **LLM** (`tools/llm.py`) | **Real API** — Groq (`api.groq.com`) with `MockProvider` fallback | LLM behavior is the heart of an agentic system. Real-API testing here gives the highest signal for the lowest risk: providers have generous free tiers, the LLM is the *one* component where mock behavior could meaningfully diverge from real behavior, and the `LLMProvider` Protocol lets us fall back to deterministic Mock when no key is configured. |
| **CRM, market, policy, LTM** | **Mock** (JSON files / in-memory dicts) | Reviewers can run the project end-to-end with zero accounts to sign up for, no rate limits to hit during the demo, and deterministic output across runs. Crafted mock data (C001's $22k Singapore wire at 3:42 AM, C003's repeated transfers to Greenwood Living) is intentionally shaped to fire specific detectors — replacing it with real public APIs would degrade the demo narrative, not strengthen it. |

**Public APIs that would map naturally to each tool in a production build:**

| Protocol | Public/Vendor API in production |
|---|---|
| `CRMProtocol` | Salesforce, Wealthbox, Redtail, Plaid (for bank-side data) |
| `MarketProtocol` | Bloomberg API, Refinitiv, IEX Cloud, Alpha Vantage |
| `PolicyProtocol` | RAG over firm policy docs + SEC/FINRA publications (vector DB) |
| `LongTermMemoryProtocol` | Postgres with WORM-compliant append-only schema (SEC 17a-4 three-year retention) |
| Sanctions check (new tool) | OFAC SDN List from US Treasury (downloadable bulk file) |

Because every tool is fronted by a `Protocol` in `wealth_advisor/tools/interfaces.py`,
swapping a mock for a real backend is a **single-file change** — no agent code
touches the new implementation. That's the contract the Protocol layer guarantees.

**Why not include a real-API impl alongside the mock?** An extra impl behind
a flag (e.g. `YahooMarketTool` using `yfinance`) was considered. Rejected
because: (a) introduces a runtime dependency that can break independently of
our code; (b) yields no marginal evaluation signal — `GroqProvider` already
proves we can integrate a real API; (c) extends total LOC without strengthening
the agent design that is actually being assessed.

---

## Error Handling

The system distinguishes recoverable from non-recoverable failures via the
exception hierarchy in `wealth_advisor/errors.py`:

```
WealthAdvisorError
├── ToolUnavailableError          (recoverable)
│   ├── LLMError
│   └── MarketDataUnavailable
├── DataUnavailableError          (non-recoverable — session aborts)
│   └── ClientNotFoundError
├── InvalidInputError
└── HITLPendingException          (control flow, not an error)
```

### Fallback matrix

| Failure | Severity | Behavior |
|---|---|---|
| Unknown client | Fatal | `ClientNotFoundError`; session aborts cleanly |
| Market data unavailable | Recoverable | `market_context = None`; warning recorded; report still produced |
| **LLM ReAct loop fails** (any turn) | Recoverable | Falls back to deterministic detection; warning recorded |
| LLM `synthesize` fails | Recoverable | Skeleton report built from template + anomaly list; `confidence_score = 0.3` as a degradation signal |
| LTM `recall` fails | Recoverable | `historical_summary = None`, warning |
| LTM `save` fails | Recoverable | Logged; session result not affected |
| Max ReAct turns reached | Recoverable | Agent stops investigating; uses tool outputs collected so far |
| Unknown firm policy topic | Recoverable | Tool returns `found=False` with the list of valid topics; agent can retry |

Recoverable failures **always**: log the event, append to `ctx.warnings`,
and reflect degradation in `report.confidence_score`. **There is no silent
failure** — a regulator looking at the trace can see exactly what went
right and wrong.

---

## Logging & Observability

Two channels:

1. **Logs** (stderr human-readable; optional JSON file via `python-json-logger`)
2. **Trace in the final JSON output** — `metadata.trace_summary` makes
   each run a single self-contained audit artifact. Tool calls appear as
   `tool.<tool_name>.call` events with the chosen arguments.

Event names are dot-separated and machine-queryable:

```
session.start | session.end
agent.<name>.start | agent.<name>.complete | agent.analyzer.reasoning
tool.<tool_name>.call           # each ReAct tool invocation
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

## Sample Input

The system reads two JSON files from `data/`:

**`data/clients.json`** — client roster (one entry per client):

```jsonc
{
  "C001": {
    "id": "C001",
    "name": "Alex Chen",
    "age": 34,
    "risk_profile": "moderate",
    "net_worth": 320000.0,
    "country": "US",
    "occupation": "software_engineer"
  }
  // ... C002, C003 also present in the file
}
```

**`data/transactions.json`** — recent transaction batch per client (excerpt
of the 12 transactions on file for C001):

```jsonc
{
  "C001": [
    {"id": "txn-1003", "timestamp": "2026-04-05T10:00:00", "amount":  8200.0,
     "category": "salary",    "merchant": "Stripe Inc",        "country": "US"},
    {"id": "txn-1007", "timestamp": "2026-04-15T11:00:00", "amount": -1800.0,
     "category": "rent",      "merchant": "Equity Residential","country": "US"},
    {"id": "txn-1008", "timestamp": "2026-04-17T03:42:00", "amount":  -650.0,
     "category": "transfer",  "merchant": "Venmo (J. Park)",   "country": "US"},
    {"id": "txn-1011", "timestamp": "2026-04-25T21:00:00", "amount":  -890.0,
     "category": "restaurant","merchant": "Carbone NYC",       "country": "US"},
    {"id": "txn-1012", "timestamp": "2026-04-28T16:00:00", "amount":-22000.0,
     "category": "wire",      "merchant": "Wise (Singapore)",  "country": "SG"}
    // ... 7 more routine transactions
  ]
}
```

Anomalies of interest the AnalyzerAgent surfaces from this batch:
- `txn-1012` — extreme outlier amount + cross-border + above KYC threshold
- `txn-1011` — within-category outlier (restaurant bill 10× the median)
- `txn-1008` — off-hours timing (3:42 AM)

## Sample Output

Verbatim from `make run-cli CLIENT=C001 REVIEWER=auto` (auto-reviewer keeps
all anomalies; an interactive HITL session would let the advisor Flag/Dismiss
each one). Reproducible — values come from the deterministic detectors;
free-text fields are LLM-generated and will vary in phrasing across runs.

```jsonc
{
  "session_id": "s-20260520-013338",
  "client_id": "C001",
  "client_name": "Alex Chen",
  "report": {
    "executive_summary": "Alex Chen's recent transaction has raised concerns due to its high value and unusual timing, warranting further verification. The transaction amount is 3.1 standard deviations from the client's typical spending pattern and is an outlier within its category.",
    "top_concerns": [
      "Unusual transaction timing and high value",
      "Transaction amount is 3.1 standard deviations from the client's typical spending pattern",
      "Transaction is an outlier within its category (restaurant) with a value of $890.00"
    ],
    "recommended_actions": [
      "Verify the transaction with Alex Chen to ensure it is legitimate",
      "Review Alex Chen's transaction history to identify any other unusual patterns",
      "Consider implementing additional monitoring or alerts for high-value transactions"
    ],
    "overall_risk_level": "medium",
    "confidence_score": 0.62,
    "references_historical": true
  },
  "anomalies": [
    {
      "id": "a-1012",
      "transaction_id": "txn-1012",
      "type": "hybrid",
      "detector": "zscore_amount + rule:cross_border_high_value",
      "score": 0.62,
      "severity": "high",
      "explanation": "Transaction amount is 3.1 standard deviations from the client's typical spending pattern.",
      "raw_signal": {
        "zscore": -3.09,
        "value": -22000.0,
        "mean": -1481.83,
        "std": 6642.10,
        "cross_border_high_value": {"country": "SG", "home": "US", "amount": -22000.0}
      },
      "decision": "keep"
    },
    {
      "id": "a-1011",
      "transaction_id": "txn-1011",
      "type": "statistical",
      "detector": "iqr_per_category",
      "score": 0.5,
      "severity": "medium",
      "explanation": "Transaction is an outlier within its category (restaurant): value $890.00 vs expected range.",
      "raw_signal": {
        "category": "restaurant", "value": -890.0,
        "lower": -610.63, "upper": 234.38
      },
      "decision": "keep"
    }
  ],
  "metadata": {
    "agents_executed": ["analyzer", "data_fetcher", "insight", "orchestrator"],
    "llm_provider_used": "groq",
    "warnings": [],
    "hitl_triggered": true,
    "trace_summary": [
      {"t": "+0ms",    "agent": "orchestrator", "event": "session.start"},
      {"t": "+5ms",    "agent": "data_fetcher", "event": "agent.data_fetcher.complete"},
      {"t": "+8ms",    "agent": "analyzer",     "event": "tool.check_historical_context.call"},
      {"t": "+12ms",   "agent": "analyzer",     "event": "tool.calculate_zscore_outliers.call"},
      {"t": "+15ms",   "agent": "analyzer",     "event": "tool.calculate_iqr_outliers.call"},
      {"t": "+18ms",   "agent": "analyzer",     "event": "tool.evaluate_rules.call"},
      {"t": "+22ms",   "agent": "analyzer",     "event": "tool.lookup_firm_policy.call"},
      {"t": "+2700ms", "agent": "orchestrator", "event": "hitl.checkpoint.start"},
      {"t": "+3460ms", "agent": "orchestrator", "event": "session.end"}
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
│   │   ├── orchestrator.py     #   state machine (split-resume)
│   │   ├── data_fetcher.py
│   │   ├── analyzer.py         #   ReAct loop with tool calling
│   │   └── insight.py
│   ├── tools/
│   │   ├── crm.py
│   │   ├── market.py
│   │   ├── stats.py
│   │   ├── rules.py
│   │   ├── policy.py           #   FirmPolicyTool (Knowledge Agent stub)
│   │   └── llm.py              #   LLMProvider Protocol + Mock + Groq
│   ├── memory/
│   │   └── long_term.py        #   JsonLongTermMemory (audit trail)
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
│   └── streamlit_app.py        # Presentation only — chat UI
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
- The user is a wealth management compliance officer (with the wealth
  advisor as a secondary user). The end client (high-net-worth individual)
  does not use this directly.
- Single user, single session at a time. No concurrency or authentication.
- "Anomaly" is shorthand for "regulatory risk signal" — the layered
  detection taxonomy (stats, IQR, rules, policy citation) is what gives it
  weight.
- Three sample clients are designed for coverage of the LTM-tier paths.
- Reviewers may or may not have an LLM API key. The system must run with
  the Mock provider out of the box.

---

## Testing

26 tests focused on critical paths:

```
tests/test_stats.py                       4 tests
tests/test_rules.py                       5 tests
tests/test_tools.py                       5 tests
tests/test_long_term_memory.py            5 tests
tests/test_orchestrator_integration.py    4 tests
tests/test_error_handling.py              3 tests
```

Intentionally skipped:
- Streamlit UI tests (manual smoke testing).
- Real LLM provider tests (flaky in CI; manual verification with Groq).
- Performance / load (out of scope).

---

## What's Out of Scope (Future Work — what a real Glynac-style product would add)

- **Communications scanning** — real-time review of advisor → client emails,
  chats, SMS for compliance issues. Would be a new `CommunicationsTool` and
  agent.
- **Real Knowledge Agent** — RAG over firm policy + SEC/FINRA rule corpus
  with vector search and citation. `FirmPolicyTool` here is a stub of this.
- **CRM automation** — auto-extraction of advisor activity into client
  records. Separate workflow.
- **WORM-compliant audit storage** — per SEC Rule 17a-4. Production
  replacement for `JsonLongTermMemory`.
- **Multi-tenant compliance frameworks** — per-firm policy bundles,
  per-client risk profile overrides.
- **Streaming real-time monitoring** — async / stream-driven version of the
  orchestrator.
- **Authentication, multi-user, RBAC**.
- **LLM evaluation framework** — eval datasets, A/B testing prompts,
  regression suite.
- **FastAPI HTTP service** — the core is ready for it; the wrapper is a
  few hours.

The system here is a focused take-home demonstration of the **patterns**
above (supervised AI, hub-and-spoke agents, tool-grounded ReAct,
audit-lineage logging). Adding any feature above is an extension on the
same architecture rather than a redesign.
