# AI Architect Agent

A vendor-neutral **AI architecture scoping and FinOps estimation tool** built in Python, Pydantic v2, and Streamlit. It takes a plain-English requirement and produces a sized reference architecture, an interactive component plate, an architecture blueprint (`.md`), and a **mock-only** starter repository (`.zip`).

Every traffic, token, prompt-cache, latency, and monthly TCO figure is computed deterministically in pure Python from static, date-stamped pricing and catalog files before any optional LLM call runs.

> **What this is not**: It is not a deployed autonomous multi-agent platform, it does not execute real MCP servers or enterprise connectors, and it does not verify or certify cloud security or compliance (SOC 2, HIPAA, GDPR, etc.). Pricing in `knowledge/` is a static snapshot; always verify live vendor pricing and compliance rules.

## What It Does (3-Screen Workflow)

### 1. Architect Workbench (Guided Discovery + Live Layered View)
* **Plain-English Intake & Guided MCQs:** Start from a plain-English requirement or a workload preset (Support Copilot, HIPAA Clinical Intake, Quote-to-Cash ERP, Engineering & Incident Ops, Legal Review, and more), then answer multiple-choice discovery questions with rule-based recommendations.
* **Live 5-Layer Architecture View:** Experience & Edge, Security & Guardrails, Agent Orchestration, Knowledge & Tools, and Evals, Ops & Infra.
* **Review Pipeline (optional, needs an OpenRouter key):** `agents/supervisor.py` runs a deterministic FinOps calculation, then three **parallel one-shot LLM critiques** (Stack Designer, Security Auditor, Eval Planner) via `ThreadPoolExecutor` with Pydantic-validated JSON handoffs, a deterministic verification gate, and an optional synthesis call. Workers do not loop, call tools, or coordinate with each other. `max_handoffs <= 4` is an arithmetic assertion on this fixed plan, not a dynamic routing limit. The Security Auditor is an **LLM rubric check**, not a security audit or proof.

### 2. Stack Builder (Interactive Component Catalog)
* **6-Slot Plate:** Swap components across `llm_gateway`, `orchestration`, `memory_retrieval`, `guardrails`, `observability`, and `deployment`.
* **Single Agent vs. Supervisor + Workers Topologies** for sizing purposes.
* **Rule-Based Compatibility Badges:** `Compliance Block`, `Latency Risk`, and `Scale Mismatch` are computed from catalog tags and heuristics (not vendor attestations), with local `+$X/mo` cost deltas.
* **Critique My Plate:** Optional one-shot OpenRouter critique of the selected plate.

### 3. Blueprint Export & Mock Starter Kit
* **Architecture Blueprint (`.md`):** 8-section scoping document (summary, sizing math, TCO, stack, topology, guardrails/HITL, eval plan, rollout) with a scope and pricing disclaimer at the top.
* **Starter Repository (`.zip`):** Jinja2 templates (`templates/single_agent_starter/`, `templates/supervisor_workers_starter/`) render a small Python sandbox with OpenRouter routing, regex PII redaction on **inputs, tool outputs, and final answers** (`guardrails.py`), **offline mock connectors only** (`mock_mcp_tools.py`, no real MCP), delimited untrusted connector context in prompts, `.env.example`, and its own offline tests.

## Design Principles

* **Deterministic Math First:** RPS, Peak TPM, agent loops, prompt-cache savings, eval sampling costs, and TCO live in `core/calculator.py` and `core/stack_engine.py`, never in LLM output.
* **Lightweight, Inspectable Stack:** Plain Python, Pydantic v2, `ThreadPoolExecutor`, `httpx`, Jinja2, and Streamlit. See `AGENTS.md` for why this app deliberately avoids LangGraph.
* **Offline-First & Safe by Default:** Works end to end without an API key. With a key, LLM critiques use `max_tokens >= 1500` and synthesis `>= 4096`; injected handoff JSON is wrapped in explicit untrusted-context delimiters to reduce prompt-injection bleed (a mitigation, not a guarantee).
* **Dated Static Data:** `knowledge/pricing_2026.json` and `knowledge/catalog.json` carry `as_of`, `verification_status`, and source notes.

## Quick Start

```powershell
uv venv --python 3.12 .venv          # or: python -m venv .venv
.venv\Scripts\activate
uv pip install -r requirements.lock  # exact pins; requirements.txt has lower bounds
streamlit run app.py
```

## Project Structure

```text
ai-architect-agent/
├── app.py                        # Streamlit 3-screen app shell and shared session state
├── .streamlit/config.toml        # Dark slate theme configuration
├── core/
│   ├── schemas.py                # Pydantic v2 domain, handoff, and verification models
│   ├── calculator.py             # Deterministic traffic, token, cache, latency, and cost math
│   ├── stack_engine.py           # 6-slot catalog matcher, compatibility badges, and TCO rollup
│   ├── discovery_wizard.py       # Guided MCQ engine and adaptive recommendation rules
│   └── openrouter_client.py      # Thin httpx OpenRouter client with token guards and JSON validation
├── agents/
│   ├── supervisor.py             # ThreadPoolExecutor hub-spoke coordinator and verification gate
│   ├── workers.py                # Deterministic FinOps + scoped Stack, Security, and Eval workers
│   └── prototype_builder.py      # Blueprint Markdown builder + Jinja2 starter repo ZIP generator
├── knowledge/
│   ├── catalog.json              # Production components across all 6 slots
│   └── pricing_2026.json         # Model token pricing, cache rates, and latency specs
├── templates/
│   ├── single_agent_starter/     # Runnable single-agent Jinja2 starter kit
│   └── supervisor_workers_starter/ # Runnable supervisor+workers Jinja2 starter kit
├── ui/
│   ├── screen_workbench.py       # Screen 1: Guided Discovery + 5-Layer Architecture
│   ├── screen_stack_builder.py   # Screen 2: Component Catalog + Divided Stack Plate
│   └── screen_export.py          # Screen 3: Blueprint Markdown + Starter ZIP export
└── tests/                        # Offline unit tests for math, stack rules, agents, UI helpers, and ZIP export

## Development & Provenance

* **AI-assisted implementation:** Much of this codebase, including this audit-repair pass, was written with AI coding assistants under human direction and review. Treat it as a portfolio/scoping project and review the code before reuse.
* **Verification command:** `python -m pytest -q` (runs fully offline; all OpenRouter calls are mocked with `httpx.MockTransport`). The same command runs in CI on Python 3.12 via `.github/workflows/ci.yml`.
* **Current limitations:**
  * Pricing, latency, and compliance tags are static, manually entered snapshots, not live vendor data.
  * Compatibility and compliance badges are heuristics, not certifications; the LLM Security Auditor is advisory only.
  * PII redaction is regex-based and best-effort (emails, phones, SSNs, card-like numbers, common API key formats); it is not a DLP product.
  * Prompt-injection delimiters reduce but do not eliminate injection risk.
  * Generated starters use mock connectors only and are not production deployments.

## License

MIT, see `LICENSE`.
