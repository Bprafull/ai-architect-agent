# AI Architect Agent

A vendor-neutral **Applied AI Architect** workspace built in Python, Pydantic v2, and Streamlit. It guides teams from a plain-English requirement to a sized, production-ready AI agent architecture, an interactive component stack builder, an executive blueprint (`.md`), and a runnable starter repository (`.zip`).

Unlike cloud-locked architecture demos or free-form chat wrappers, every traffic, token, prompt-cache, latency, and monthly TCO figure is computed deterministically in pure Python before any LLM call runs.

## What It Does (3-Screen Workflow)

### 1. Architect Workbench (Guided Discovery + Live Layered View)
* **Plain-English Intake & Guided MCQs:** Start from a plain-English requirement or pick from enterprise workload presets (Support Copilot, HIPAA Clinical Intake, Quote-to-Cash ERP, Engineering & Incident Ops, Legal Review, and more). Answer multiple-choice discovery questions with adaptive recommendations and one-line Architect Notes.
* **Live 5-Layer Architecture View:** Updates in real time across Experience & Edge, Security & Guardrails, Agent Orchestration, Knowledge & MCP Tools, and Evals, Ops & Infra.
* **Parallel Multi-Agent Review:** Runs a deterministic FinOps calculator first, then dispatches scoped Stack Designer, Security Auditor, and Eval Planner workers in parallel via `ThreadPoolExecutor` with strict Pydantic handoffs (`max_handoffs <= 4`) and a pre-synthesis verification gate.

### 2. Stack Builder (Interactive Component Catalog)
* **Buffet-Style 6-Slot Plate:** Swap components across `llm_gateway`, `orchestration`, `memory_retrieval`, `guardrails`, `observability`, and `deployment` (AWS, Azure, GCP, Databricks, and Self-Hosted options).
* **Single Agent vs. Multi-Agent Topologies:** Toggle between `Single Agent` and `Supervisor + Workers` with tabbed supervisor and worker trays.
* **Live Compatibility Guardrails:** Automatically tags cards with `Compliance Block` (disabling unsafe additions), `Latency Risk`, and `Scale Mismatch`, shows instant `+$X/mo` cost deltas locally, and locks the `Prod Ready` gate until all 6 slots pass.
* **Critique My Plate:** Sends the custom plate to OpenRouter for a structured cross-component risk review before regenerating the blueprint.

### 3. Blueprint Export & Starter Prototype Builder
* **Executive Architecture Blueprint (`.md`):** Exports an 8-section specification covering executive summary, traffic/token/TCO math, trade-off comparisons, cloud services, MCP boundaries, HITL oversight triggers, LLM-as-a-Judge eval plans, and rollout gates.
* **Starter Prototype Repository (`.zip`):** Uses verified Jinja2 starter templates (`templates/single_agent_starter/` and `templates/supervisor_workers_starter/`) to package a runnable Python sandbox containing OpenRouter routing, regex PII redaction (`guardrails.py`), offline mock MCP connectors (`mock_mcp_tools.py`), `.env.example`, and starter tests (`tests/test_starter.py`).

## Design Principles

* **Deterministic Math First:** RPS, Peak TPM, multi-turn agent loops, prompt-cache savings, eval sampling costs, and monthly TCO live in `core/calculator.py` and `core/stack_engine.py`, never in LLM guesses.
* **Lightweight, Inspectable Stack:** Uses plain Python, Pydantic v2, `ThreadPoolExecutor`, `httpx`, Jinja2, and Streamlit rather than heavy orchestration frameworks, keeping local memory usage low and debugging transparent.
* **Offline-First & Safe by Default:** Works end to end without an API key using deterministic defaults and mock enterprise connectors. Providing an OpenRouter API key unlocks live multi-agent reviews, plate critiques, and domain-customized starter prompts with enforced `max_tokens` headroom (`>= 1500` for critiques, `>= 4096` for synthesis).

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
└── tests/                        # Unit tests for math, stack rules, agents, UI helpers, and ZIP export