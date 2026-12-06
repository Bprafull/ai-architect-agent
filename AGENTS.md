# Project Rules for AI Architect Agent

## Stack & Environment Constraints
- Runtime: Python inside `.venv` on Windows 11 (keep RAM and dependencies lightweight).
- Allowed core packages: `streamlit`, `pydantic`, `httpx`, `jinja2`, `pyyaml`, `pytest`.
- Do NOT introduce LangGraph, CrewAI, AutoGen, or heavy vector/ML dependencies.
- Route all LLM calls through OpenRouter (`core/openrouter_client.py`).

## Engineering & Safety Rules
1. Never let an LLM calculate RPS, Peak TPM, cache savings, latency sums, or monthly TCO. All math must live in `core/calculator.py` and `core/stack_engine.py` with `pytest` coverage.
2. Always set `max_tokens` >= 4096 for blueprint synthesis and >= 1500 for structured critiques to prevent JSON truncation.
3. All multi-agent orchestration inside `agents/supervisor.py` must use plain Python `ThreadPoolExecutor` with strict Pydantic handoffs and `max_handoffs <= 4`.
4. Every generated starter prototype in `templates/` must default to mock enterprise connectors (no live credentials) and include automated input PII redaction.

## Workflow & Verification
- Before editing code, print a brief plan and a logic trace table for any rule/math function.
- After every milestone, run `pytest -q` and fix all failures before moving on.