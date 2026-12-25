# Project Rules for AI Architect Agent

## What This App Is
A deterministic FinOps/architecture scoping tool and mock starter-kit generator. It is not a deployed
autonomous multi-agent platform, does not execute real MCP servers, and does not certify cloud security
or compliance. Keep code, UI copy, and docs consistent with that scope.

## Stack & Environment Constraints
- Runtime: Python 3.12 inside `.venv` on Windows 11 (keep RAM and dependencies lightweight).
- Allowed core packages: `streamlit`, `pydantic`, `httpx`, `jinja2`, `pyyaml`, `pytest`.
- `requirements.txt` holds compatible lower bounds; `requirements.lock` holds exact pins (regenerate with
  `uv pip compile requirements.txt --universal --python-version 3.12 -o requirements.lock`).
- Do NOT introduce LangGraph, CrewAI, AutoGen, or heavy vector/ML dependencies.
- Route all LLM calls through OpenRouter (`core/openrouter_client.py`).

### Why no LangGraph here
This app's "agents" are a fixed, non-looping pipeline: one deterministic FinOps step plus three
independent one-shot LLM critiques and an optional synthesis call. There is no stateful graph, cycle,
checkpointing, or tool-calling loop to manage, so a plain `ThreadPoolExecutor` is simpler, cheaper, and
easier to test. This is a scope decision for this scoping app only, not a judgement against LangGraph;
the separate plug-and-play LangGraph repo targets real stateful agent runtimes where a graph framework fits.

## Engineering & Safety Rules
1. Never let an LLM calculate RPS, Peak TPM, cache savings, latency sums, or monthly TCO. All math must live in `core/calculator.py` and `core/stack_engine.py` with `pytest` coverage.
2. Always set `max_tokens` >= 4096 for blueprint synthesis and >= 1500 for structured critiques to prevent JSON truncation.
3. All multi-agent orchestration inside `agents/supervisor.py` must use plain Python `ThreadPoolExecutor` with strict Pydantic handoffs and `max_handoffs <= 4` (an arithmetic assertion on the fixed plan size, not dynamic routing).
4. Every generated starter prototype in `templates/` must default to mock enterprise connectors (no live credentials) and include automated PII redaction on inputs AND outputs (tool outputs and final answers).
5. Wrap any injected handoff or connector context in LLM prompts with explicit untrusted-context delimiters (`wrap_untrusted_context` in core, `CONTEXT_BEGIN`/`CONTEXT_END` in starters).
6. `knowledge/*.json` must carry `as_of`, `verification_status`, and source notes; UI and exported blueprints must remind users to verify live vendor pricing and compliance rules.
7. Never hardcode API keys or secrets.

## Workflow & Verification
- Before editing code, print a brief plan and a logic trace table for any rule/math function.
- After every milestone, run `python -m pytest -q` and fix all failures before moving on. CI (`.github/workflows/ci.yml`) runs the same suite offline on Python 3.12.
