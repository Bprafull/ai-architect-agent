# AI Architect Agent

**Turns a plain-English AI requirement into a sized reference architecture and a monthly cost estimate. The math is done in Python. An LLM is only used to critique.**

[**Live demo**](https://ai-architect-agent.streamlit.app/) · no API key needed · 49 offline tests · Python 3.12 · MIT

![AI Architect Agent: workbench with the 5-layer architecture view and KPI strip](docs/screenshot.png)

---

## Why I built it

Someone asks: "We want an AI support copilot for 12,000 tickets a day. What will it cost, and what do we need to build it?"

A useful answer is a page of numbers: requests per second, tokens per request, peak tokens per minute, prompt-cache savings, p95 latency against the SLA, monthly TCO, guardrails, an eval plan and a rollout order. In most teams that page is a spreadsheet, and it breaks the moment someone swaps a model or adds a tool call.

This tool builds that page in one pass. You describe the workload, answer 12 guided questions, and you get the architecture, the sizing math, the cost, and an exportable blueprint. Every number comes from code, so it is repeatable and it can be tested.

## What it does

### 1. Architect Workbench

- Plain-English intake, 10 enterprise use cases (Support Copilot, HIPAA Clinical Intake, Quote-to-Cash ERP, Engineering & Incident Ops, Legal Contract Review, Financial Research Analyst, Sales SDR, HR/IT Service Desk, E-Commerce Refund Concierge, Supply Chain Planning) or your own prompt.
- A 12-step guided discovery wizard with 54 options, each with a rule-based recommendation and a one-line architect note.
- A live 5-layer architecture view: Experience & Edge, Security & Guardrails, Agent Orchestration, Knowledge & Tools, Evals, Ops & Infra.
- A KPI strip that updates as you answer: monthly TCO, p95 latency against the SLA, peak TPM, and a gate status.

### 2. Stack Builder

- A 6-slot plate: `llm_gateway`, `orchestration`, `memory_retrieval`, `guardrails`, `observability`, `deployment`.
- Swap any slot across 27 catalog components and watch the TCO change.
- Rule-based compatibility badges (Compliance Block, Latency Risk, Scale Mismatch), each with its reason and a `+$X/mo` cost delta.

### 3. Blueprint Export

- An 8-section Markdown blueprint: executive summary, sizing, TCO, stack, topology with a Mermaid diagram, guardrails and HITL policy, eval plan, rollout.
- A starter repository as a `.zip`: Jinja2-rendered Python sandbox with OpenRouter routing, regex PII redaction on inputs, tool outputs and final answers, offline mock connectors, and its own tests.

## Try it in two minutes

1. Open the [live demo](https://ai-architect-agent.streamlit.app/). No key needed.
2. Pick **Support Copilot** in step 1, then take the recommended option for the rest.
3. Watch the KPI strip and the 5-layer diagram on the right.
4. Open **Stack Builder** and swap the LLM gateway or the orchestration slot.
5. Open **Blueprint Export** and download the `.md` and the `.zip`.

The OpenRouter key in the sidebar is optional. It only unlocks the LLM review panel.

## How it is built

### Rule one: an LLM never does the math

Requests per second, peak TPM, prompt-cache savings, replay tokens across agent turns, eval judge cost, latency from TTFT and output speed, and monthly TCO all live in `core/calculator.py` and `core/stack_engine.py`. They are pure functions over Pydantic models, covered by tests, and they return the same answer every time.

The LLM, when you give it a key, reads those numbers and writes prose about them. It never produces one.

### The pipeline

```mermaid
flowchart TD
    A[Plain-English goal or 10 presets] --> B[12-step discovery wizard]
    B --> C[WorkloadRequirements Pydantic model]
    C --> D[core/calculator.py: RPS, tokens, cache, latency, cost]
    C --> E[core/stack_engine.py: 6-slot matcher, badges, TCO]
    D --> F[5-layer architecture view + KPI strip]
    E --> F
    F --> G{OpenRouter key set?}
    G -- no --> J[Blueprint .md + starter .zip]
    G -- yes --> H[ThreadPoolExecutor: 3 parallel one-shot critiques]
    H --> I[Deterministic verification gate]
    I --> J
```

### The LLM review panel (optional)

`agents/supervisor.py` runs three independent one-shot critiques in parallel: Stack Designer, Security Auditor, Eval Planner. Each gets a Pydantic-built input, returns JSON validated against a Pydantic output model, and hands it back through `ThreadPoolExecutor`. Then a deterministic gate checks the result, and an optional synthesis call writes the executive summary.

The workers do not loop, call tools, or talk to each other. The "supervisor" is a fixed plan, not a router. That is deliberate: a review is three questions, not a stateful graph.

### The verification gate

Before any synthesis, `run_verification_gate` checks the LLM output against the deterministic numbers: budget cap exceeded, VPC or on-prem isolation violated, a blocker badge on the stack, or a security posture of `fail`. A failed gate blocks the synthesis. LLM text cannot quietly override the calculator.

### The starter kit

`agents/prototype_builder.py` renders `templates/single_agent_starter/` or `templates/supervisor_workers_starter/` with Jinja2 into a small runnable repo: OpenRouter client, `guardrails.py` with regex PII redaction, `mock_mcp_tools.py` with offline fixtures, `.env.example`, and a test file. It ships with no credentials and no real connectors.

### Safety details that matter

- Connector and handoff text is wrapped in explicit untrusted-context delimiters before it reaches a prompt.
- `max_tokens` is validated per task type (1500 for critiques, 4096 for synthesis) so JSON does not truncate mid-object.
- API keys are read from the environment or the sidebar and never written to disk.
- `AGENTS.md` holds the engineering rules the code was built against, including the no-math-in-LLM rule.

## What a reviewer should read

| File | What is in it | Why it matters |
| --- | --- | --- |
| `core/calculator.py` | Token accounting with cache split and replay tokens, latency from TTFT and TPS, eval judge cost, TCO | The core of the product, pure functions, fully tested |
| `core/stack_engine.py` | 6-slot matcher, compliance / scale / latency badges, TCO rollup | Where the architecture rules live |
| `core/schemas.py` | 426 lines of Pydantic v2 models for domain, handoffs and gate results | The contract between every module |
| `core/discovery_wizard.py` | 12 steps, 54 options, adaptive recommendation rules | The guided path a non-architect can follow |
| `agents/supervisor.py` | Parallel critiques, Pydantic handoffs, verification gate | The only place an LLM touches the flow |
| `agents/prototype_builder.py` | Blueprint Markdown builder and Jinja2 starter ZIP | The deliverable a customer actually takes away |
| `tests/` | 49 tests, fully offline, HTTP mocked with `httpx.MockTransport` | Proof the math and rules hold |
| `.github/workflows/ci.yml` | Pytest on Python 3.12 with no API key | The suite runs on every push |

## Numbers in the repo

- 9,140 lines of Python: 7,013 application code, 2,127 tests.
- 49 tests, all offline, about 2 seconds.
- 27 catalog components across 6 slots; 9 models with dated pricing, cache rates and latency.
- 12 wizard steps, 54 options, 10 use cases.
- CI on Python 3.12, no API key, HTTP mocked.

## Design decisions

| Decision | Why | What it costs |
| --- | --- | --- |
| The LLM never computes a number | Cost math has to be repeatable and testable | The pricing file is maintained by hand |
| Three parallel one-shot critiques, not a looping agent | A review is a fixed 3-question plan; no state to checkpoint | No multi-step tool use inside the review |
| Plain `ThreadPoolExecutor`, no LangGraph | Nothing to route, retry or checkpoint | Fewer framework features, less to learn |
| Static dated pricing with `as_of` and `verification_status` | Honest about what the numbers are | Prices drift; the user must verify |
| Mock connectors only in the starter | No credentials shipped, runs offline | Not a working integration |
| Works with no API key | The demo is usable in one click | LLM sections stay empty until a key is added |

## What this is not

- Not a deployed multi-agent platform. The "agents" are one deterministic FinOps step plus three one-shot LLM critiques.
- Not a real MCP client. Starter connectors are offline mocks.
- Not a security or compliance certification. The Security Auditor is an LLM rubric check, and compliance badges are heuristics over catalog tags.
- Not live pricing. `knowledge/pricing_2026.json` and `knowledge/catalog.json` are dated snapshots (`as_of` 2026-12-26, status `unverified_static_snapshot`). Verify vendor pricing and compliance before relying on them.
- Not a DLP product. PII redaction is regex-based and best-effort.

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.lock  # exact pins; requirements.txt has lower bounds
streamlit run app.py
```

Run the tests:

```bash
python -m pytest -q
```

No API key is needed for either. To turn on the LLM review panel, add an OpenRouter key in the sidebar or set `OPENROUTER_API_KEY`.

## Project structure

```text
ai-architect-agent/
├── app.py                        # Streamlit shell and shared session state
├── core/
│   ├── schemas.py                # Pydantic v2 domain, handoff and verification models
│   ├── calculator.py             # Traffic, token, cache, latency and cost math
│   ├── stack_engine.py           # 6-slot matcher, compatibility badges, TCO rollup
│   ├── discovery_wizard.py       # 12-step MCQ engine and recommendation rules
│   └── openrouter_client.py      # httpx client with token guards and JSON validation
├── agents/
│   ├── supervisor.py             # Parallel critiques and the verification gate
│   ├── workers.py                # FinOps, Stack, Security and Eval workers
│   └── prototype_builder.py      # Blueprint Markdown and Jinja2 starter ZIP
├── knowledge/
│   ├── catalog.json              # 27 components across 6 slots
│   └── pricing_2026.json         # 9 models: pricing, cache rates, latency
├── templates/                    # Two Jinja2 starter kits
├── ui/                           # Three Streamlit screens
├── tests/                        # 49 offline tests
├── AGENTS.md                     # The engineering rules this code was built against
└── .github/workflows/ci.yml      # Pytest on Python 3.12
```

## How this was written

The code was written with AI coding assistants under my direction and review. The rules they were held to (no math in the LLM, strict Pydantic handoffs, mock connectors, dated data) are written down in `AGENTS.md`. The design decisions above, the scope, and what the tool refuses to claim are mine. Read the code before reusing it.

## Limitations and what I would do next

- Refresh pricing from vendor pages on a schedule and diff it against the snapshot.
- Run the generated starter kit in an eval harness and score it, so the blueprint's eval plan has evidence behind it.
- Replace the heuristic compliance tags with a checked vendor matrix.
- Add a CLI and JSON export so the same numbers can be produced in CI.

## License

MIT, see `LICENSE`.
