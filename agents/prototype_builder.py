"""Executive Markdown Blueprint generator and Jinja2 Starter Prototype ZIP builder."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel, Field

from core.calculator import calculate_workload, load_pricing_catalog
from core.openrouter_client import (
    MIN_CRITIQUE_MAX_TOKENS,
    MIN_SYNTHESIS_MAX_TOKENS,
    OpenRouterClient,
    OpenRouterConfigError,
    OpenRouterResponseError,
)
from core.schemas import (
    ArchitecturePattern,
    CalculatorResult,
    CatalogComponent,
    ModelPricing,
    ProductionSlot,
    StackEvaluation,
    SupervisorRunResult,
    WorkloadRequirements,
)
from core.stack_engine import REQUIRED_SLOTS, evaluate_stack, load_catalog
from ui.screen_stack_builder import PlateEvaluation, evaluate_plate_state
from ui.screen_workbench import build_mermaid_diagram

TEMPLATES_ROOT = Path(__file__).resolve().parent.parent / "templates"

CUSTOMIZATION_SYSTEM_PROMPT = """You are tailoring a generated AI agent starter repository.
Return strictly valid JSON matching StarterCustomization with keys:
- domain_system_prompt (string: concise production system prompt for the workload)
- sample_test_cases (array of 2 objects, each with keys "name", "user_input", "expected_tool" where expected_tool is one of "salesforce", "zendesk", "db")
Do NOT recalculate any FinOps or latency numbers."""


class StarterCustomization(BaseModel):
    """Domain prompt and sample test cases injected into the generated starter repo."""

    domain_system_prompt: str = Field(..., min_length=1)
    sample_test_cases: list[dict[str, str]] = Field(default_factory=list, min_length=1)


class PrototypeBundle(BaseModel):
    """In-memory generated starter repository ZIP plus rendered file contents."""

    zip_bytes: bytes
    files: dict[str, str]
    template_dir: str
    used_openrouter: bool
    customization: StarterCustomization
    fallback_reason: Optional[str] = None


def _default_customization(requirements: WorkloadRequirements) -> StarterCustomization:
    """Deterministic fallback domain prompt and test cases when OpenRouter is not used."""
    prompt = (
        f"You are the {requirements.workload_name} enterprise AI assistant. "
        f"Operate within {requirements.deployment_preference.value} isolation "
        f"({requirements.data_residency} residency), never bypass PII guardrails, "
        "and ground every response in verified connector outputs."
    )
    cases = [
        {
            "name": "salesforce_account_lookup",
            "user_input": "Check enterprise tier status for jane.doe@acme.io",
            "expected_tool": "salesforce",
        },
        {
            "name": "zendesk_ticket_triage",
            "user_input": "Summarize open SSO ticket priority for 415-555-0199",
            "expected_tool": "zendesk",
        },
    ]
    return StarterCustomization(domain_system_prompt=prompt, sample_test_cases=cases)


def _customize_via_openrouter(
    requirements: WorkloadRequirements,
    client: OpenRouterClient,
) -> StarterCustomization:
    """Request tailored system prompt & sample test cases with max_tokens >= 1500."""
    payload = {
        "workload_name": requirements.workload_name,
        "pattern": requirements.topology.pattern.value,
        "primary_model_id": requirements.topology.primary_model_id,
        "worker_model_id": requirements.topology.worker_model_id,
        "compliance_requirements": requirements.compliance_requirements,
        "deployment_preference": requirements.deployment_preference.value,
        "data_residency": requirements.data_residency,
    }
    raw = client.complete_structured(
        system_prompt=CUSTOMIZATION_SYSTEM_PROMPT,
        user_prompt=json.dumps(payload, indent=2),
        response_model=StarterCustomization,
        task_type="critique",
        max_tokens=MIN_CRITIQUE_MAX_TOKENS,
    )
    normalized_cases: list[dict[str, str]] = []
    for idx, case in enumerate(raw.sample_test_cases):
        tool = str(case.get("expected_tool", "salesforce")).strip().lower()
        if tool not in {"salesforce", "zendesk", "db"}:
            tool = "salesforce"
        normalized_cases.append(
            {
                "name": str(case.get("name", f"case_{idx + 1}")),
                "user_input": str(case.get("user_input", "Check mock account status")),
                "expected_tool": tool,
            }
        )
    if not normalized_cases:
        normalized_cases = _default_customization(requirements).sample_test_cases
    return StarterCustomization(
        domain_system_prompt=raw.domain_system_prompt.strip(),
        sample_test_cases=normalized_cases,
    )


def _resolve_export_context(
    requirements: WorkloadRequirements,
    stack_plate: Optional[dict[ProductionSlot, Optional[str]]] = None,
    slot_overrides: Optional[dict[ProductionSlot, str]] = None,
    plate_validation: Optional[PlateEvaluation] = None,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> tuple[PlateEvaluation, StackEvaluation, CalculatorResult]:
    """Resolve authoritative PlateEvaluation, StackEvaluation, and CalculatorResult."""
    components = catalog if catalog is not None else load_catalog()
    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()

    if plate_validation is not None:
        plate_eval = plate_validation
    elif stack_plate is not None:
        plate_eval = evaluate_plate_state(
            stack_plate,
            requirements,
            catalog=components,
            pricing_catalog=models,
        )
    elif slot_overrides and len(slot_overrides) == len(REQUIRED_SLOTS):
        plate_eval = evaluate_plate_state(
            {slot: slot_overrides[slot] for slot in REQUIRED_SLOTS},
            requirements,
            catalog=components,
            pricing_catalog=models,
        )
    else:
        auto_eval, _ = evaluate_stack(
            requirements,
            selected_overrides=slot_overrides,
            catalog=components,
            pricing_catalog=models,
        )
        auto_plate: dict[ProductionSlot, Optional[str]] = {
            slot: rec.selected.id for slot, rec in auto_eval.slots.items()
        }
        plate_eval = evaluate_plate_state(
            auto_plate,
            requirements,
            catalog=components,
            pricing_catalog=models,
        )

    if plate_eval.stack_evaluation is not None and plate_eval.calculator_result is not None:
        return plate_eval, plate_eval.stack_evaluation, plate_eval.calculator_result

    fallback_eval, fallback_calc = evaluate_stack(
        requirements,
        selected_overrides=slot_overrides,
        catalog=components,
        pricing_catalog=models,
    )
    calc_res = plate_eval.calculator_result or fallback_calc
    return plate_eval, fallback_eval, calc_res


BLUEPRINT_DISCLAIMER = '> **Scope & Disclaimer**: This blueprint is a deterministic FinOps/architecture scoping estimate generated from static, date-stamped pricing and catalog data (`knowledge/pricing_2026.json`, `knowledge/catalog.json`). It is not a deployed system, not a security audit, and not a cloud or compliance certification. Any LLM review sections are advisory one-shot critiques. Starter-kit connectors are offline mocks (no real MCP servers). Verify live vendor pricing, quotas, and compliance obligations (e.g. HIPAA BAAs, GDPR residency) with each provider before relying on these figures.'


def build_blueprint_markdown(
    requirements: WorkloadRequirements,
    stack_plate: Optional[dict[ProductionSlot, Optional[str]]] = None,
    slot_overrides: Optional[dict[ProductionSlot, str]] = None,
    plate_validation: Optional[PlateEvaluation] = None,
    supervisor_result: Optional[SupervisorRunResult] = None,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> str:
    """Generate a complete 8-section executive Architecture Blueprint Markdown document."""
    components = catalog if catalog is not None else load_catalog()
    by_id = {c.id: c for c in components}
    plate_eval, stack_eval, calc_res = _resolve_export_context(
        requirements,
        stack_plate=stack_plate,
        slot_overrides=slot_overrides,
        plate_validation=plate_validation,
        catalog=components,
        pricing_catalog=pricing_catalog,
    )
    mermaid_diagram = build_mermaid_diagram(requirements, stack_eval)

    worker_model_display = calc_res.worker_model_id or "N/A (Single Agent)"
    compliance_str = ", ".join(requirements.compliance_requirements) or "None specified"
    budget_str = (
        f"${requirements.monthly_budget_usd:,.2f}/mo"
        if requirements.monthly_budget_usd is not None
        else "Uncapped"
    )

    slot_table_lines = [
        "| Production Slot | Selected Component | Monthly Cost (USD) | Latency Overhead | Max RPS |",
        "|---|---|---:|---:|---:|",
    ]
    for slot in REQUIRED_SLOTS:
        assigned_id = plate_eval.plate.get(slot)
        if assigned_id and assigned_id in by_id:
            comp = by_id[assigned_id]
            cost = (
                stack_eval.slots[slot].monthly_slot_cost_usd
                if plate_eval.stack_evaluation is not None
                else comp.base_monthly_usd
                + (calc_res.traffic.monthly_requests / 1000.0) * comp.per_1k_requests_usd
            )
            slot_table_lines.append(
                f"| `{slot.value}` | {comp.name} (`{comp.id}`) | ${cost:,.2f} | "
                f"{comp.latency_overhead_ms:.0f} ms | {comp.max_rps:,.0f} |"
            )
        else:
            slot_table_lines.append(f"| `{slot.value}` | _Unassigned_ | $0.00 | 0 ms | - |")

    exec_note = (
        supervisor_result.blueprint.executive_summary
        if supervisor_result and supervisor_result.blueprint
        else (
            f"Deterministic architecture blueprint for **{requirements.workload_name}** "
            f"running in `{requirements.topology.pattern.value}` mode under "
            f"`{requirements.deployment_preference.value}` isolation."
        )
    )

    if supervisor_result and supervisor_result.eval_plan:
        eval_metrics = supervisor_result.eval_plan.offline_metrics
        eval_slos = supervisor_result.eval_plan.online_slos
        eval_gates = supervisor_result.eval_plan.regression_gates
        golden_size = supervisor_result.eval_plan.golden_dataset_size
    else:
        golden_size = requirements.eval_strategy.golden_set_size
        eval_metrics = [
            *requirements.eval_strategy.rubric_criteria,
            "pydantic_schema_validity",
            "pii_redaction_recall",
        ]
        eval_slos = [
            f"P50 latency <= {requirements.max_latency_ms:,.0f} ms",
            f"Peak throughput >= {calc_res.traffic.peak_rps:.2f} RPS",
            f"Online LLM-as-a-Judge trace sampling: {requirements.eval_strategy.online_sample_rate * 100:.0f}%",
            "Zero unredacted PII egress",
        ]
        eval_gates = [
            "Block release if golden dataset accuracy regresses > 2%",
            "Block release on any Compliance Block or Scale Mismatch blocker",
        ]

    hitl = requirements.hitl_policy
    hitl_rules_md = "\n".join(f"  - {rule}" for rule in hitl.trigger_rules)
    eval_cfg = requirements.eval_strategy

    block_lines = (
        "\n".join(f"- **BLOCKER**: {reason}" for reason in plate_eval.block_reasons)
        if plate_eval.block_reasons
        else "- No blocking compatibility, budget, or isolation violations detected."
    )

    badge_lines = (
        "\n".join(
            f"- **{b.badge_type.value}** (`{b.severity.value}`, `{b.slot.value}`): {b.reason}"
            for b in plate_eval.badges
        )
        if plate_eval.badges
        else "- None (all 6 slots pass compliance, latency, and scale checks)."
    )

    sections = [
        f"# Architecture Blueprint — {requirements.workload_name}",
        "",
        BLUEPRINT_DISCLAIMER,
        "",
        "## 1. Executive Summary",
        exec_note,
        "",
        f"- **Readiness Gate**: `{plate_eval.status_label}` ({plate_eval.populated_slots}/6 slots assigned)",
        f"- **Cloud Provider & Topology**: `{requirements.cloud_provider}` / `{requirements.topology.pattern.value}`",
        f"- **Primary / Worker Models**: `{requirements.topology.primary_model_id}` / `{worker_model_display}`",
        f"- **Isolation & Residency**: `{requirements.deployment_preference.value}` / `{requirements.data_residency}`",
        f"- **Compliance Scope**: {compliance_str}",
        "",
        "## 2. Traffic, Token & Latency Sizing",
        f"- **Daily Requests**: {requirements.traffic.daily_requests:,} ({requirements.traffic.active_hours_per_day:.1f} active hrs/day, {requirements.traffic.peak_multiplier:.1f}x burst)",
        f"- **Average / Peak RPS**: {calc_res.traffic.avg_rps:.3f} RPS / **{calc_res.traffic.peak_rps:.2f} RPS**",
        f"- **Average / Peak TPM**: {calc_res.traffic.avg_tpm:,.0f} TPM / **{calc_res.traffic.peak_tpm:,.0f} TPM**",
        f"- **Per-Request Tokens**: {calc_res.tokens.cached_input_tokens_per_req:,} cached in + {calc_res.tokens.uncached_input_tokens_per_req:,} uncached in + {calc_res.tokens.output_tokens_per_req:,} out = **{calc_res.tokens.total_tokens_per_req:,} total**",
        f"- **Latency Budget vs Estimate**: P50 **{plate_eval.total_p50_latency_ms:,.0f} ms** (LLM {calc_res.latency.llm_latency_ms:,.0f} ms + Stack {plate_eval.total_overhead_ms:,.0f} ms) vs SLA {requirements.max_latency_ms:,.0f} ms",
        "",
        "## 3. FinOps & Monthly TCO Breakdown",
        f"- **Monthly LLM Spend**: ${plate_eval.monthly_llm_usd:,.2f}/mo (${calc_res.cost.cost_per_request_usd:.5f}/req)",
        f"- **Monthly Infrastructure Spend**: ${plate_eval.monthly_infra_usd:,.2f}/mo",
        f"- **Monthly LLM-as-a-Judge Eval Spend**: ${calc_res.cost.eval_judge_monthly_usd:,.2f}/mo ({eval_cfg.online_sample_rate * 100:.0f}% online sampling + {eval_cfg.ci_runs_per_month} CI runs/mo)",
        f"- **Monthly Total TCO**: **${plate_eval.monthly_total_tco_usd:,.2f}/mo** (Budget Cap: {budget_str})",
        f"- **Prompt Cache Savings**: **${calc_res.cost.monthly_cache_savings_usd:,.2f}/mo** ({calc_res.cost.cache_savings_pct:.1f}% saved vs uncached ${calc_res.cost.uncached_monthly_llm_usd:,.2f}/mo)",
        "",
        "## 4. Six-Slot Production Stack",
        *slot_table_lines,
        "",
        "## 5. Architecture Topology & Mermaid Diagram",
        (
            f"- **Execution Model**: Plain Python `ThreadPoolExecutor` with strict Pydantic handoffs (`handoffs={requirements.topology.handoffs_per_request} <= 4`, `parallel={requirements.topology.parallel_workers}`)"
            if requirements.topology.pattern == ArchitecturePattern.SUPERVISOR_WORKERS
            else f"- **Execution Model**: Single Agent loop (`turns_per_request={requirements.topology.turns_per_request}`)"
        ),
        "",
        "```mermaid",
        mermaid_diagram,
        "```",
        "",
        "## 6. Security, Compliance, Guardrails & HITL Policy",
        f"- **Boundary Policy**: `{requirements.deployment_preference.value}` deployment on `{requirements.cloud_provider}` with `{requirements.data_residency}` data residency",
        "- **Automated Input & Output PII Redaction (starter kit)**: Deterministic regex scrubbing for emails, phone numbers, SSN/PANs, and API keys on inputs before OpenRouter egress and on tool outputs and final answers (best-effort regex, not a DLP guarantee)",
        "- **Safe Connector Defaults**: Offline mock Salesforce, Zendesk, and DB connectors with zero live credentials (mock-only; no real MCP execution)",
        f"- **HITL Execution Policy**: `{hitl.mode.value}` | Dollar Threshold: `${hitl.dollar_threshold_usd:,.0f}` | Confidence Floor: `{hitl.confidence_floor:.2f}` | Timeout SLA: `{hitl.approval_timeout_minutes} min`",
        f"- **Gradual Rollout Path**: {hitl.rollout_path}",
        "- **HITL Escalation Triggers**:",
        hitl_rules_md,
        "",
        "### Active Compatibility Badges",
        badge_lines,
        "",
        "## 7. Evaluation, LLM-as-a-Judge & Reliability Plan",
        f"- **Eval Framework & Judge Model**: `{eval_cfg.provider_component_id}` using `{eval_cfg.judge_model_id}` (LLM-as-a-Judge enabled: `{eval_cfg.enable_llm_judge}`)",
        f"- **Trajectory Evaluation**: `{eval_cfg.trajectory_eval_enabled}` | **Online Trace Sampling**: `{eval_cfg.online_sample_rate * 100:.0f}%`",
        f"- **Human Golden-Set Calibration**: {golden_size} curated examples ({eval_cfg.ci_runs_per_month} CI runs/mo)",
        "- **Offline Metrics**: " + ", ".join(eval_metrics),
        "- **Online SLOs**: " + "; ".join(eval_slos),
        "- **Regression Gates**: " + "; ".join(eval_gates),
        "",
        "## 8. Compatibility Gate & Rollout Plan",
        block_lines,
        "",
        "1. **Phase 1 — Offline Validation**: Run `pytest -v` with mock enterprise connectors and verify PII redaction + schema assertions.",
        "2. **Phase 2 — Shadow Canary**: Route 5% mirrored traffic through the locked LLM Gateway and Guardrails slots under OpenTelemetry monitoring.",
        "3. **Phase 3 — Production Cutover**: Promote to 100% traffic once online P95 latency and zero-PII SLOs hold for 7 days.",
    ]
    return "\n".join(sections) + "\n"


def build_prototype_zip(
    requirements: WorkloadRequirements,
    stack_plate: Optional[dict[ProductionSlot, Optional[str]]] = None,
    slot_overrides: Optional[dict[ProductionSlot, str]] = None,
    plate_validation: Optional[PlateEvaluation] = None,
    openrouter_api_key: Optional[str] = None,
    client: Optional[OpenRouterClient] = None,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> PrototypeBundle:
    """Render the matching Jinja2 starter template into a deterministic ZIP archive."""
    components = catalog if catalog is not None else load_catalog()
    by_id = {c.id: c for c in components}
    plate_eval, stack_eval, calc_res = _resolve_export_context(
        requirements,
        stack_plate=stack_plate,
        slot_overrides=slot_overrides,
        plate_validation=plate_validation,
        catalog=components,
        pricing_catalog=pricing_catalog,
    )

    template_name = (
        "single_agent_starter"
        if requirements.topology.pattern == ArchitecturePattern.SINGLE_AGENT
        else "supervisor_workers_starter"
    )
    template_path = TEMPLATES_ROOT / template_name
    if not template_path.is_dir():
        raise FileNotFoundError(f"Missing starter template directory: {template_path}")

    used_openrouter = False
    fallback_reason: Optional[str] = None
    customization = _default_customization(requirements)

    if client is not None:
        try:
            customization = _customize_via_openrouter(requirements, client)
            used_openrouter = True
        except (OpenRouterConfigError, OpenRouterResponseError) as exc:
            fallback_reason = str(exc)
    elif openrouter_api_key and openrouter_api_key.strip():
        temp_client = OpenRouterClient(api_key=openrouter_api_key.strip())
        try:
            customization = _customize_via_openrouter(requirements, temp_client)
            used_openrouter = True
        except (OpenRouterConfigError, OpenRouterResponseError) as exc:
            fallback_reason = str(exc)
        finally:
            temp_client.close()

    slot_display_map: dict[str, str] = {}
    for slot in REQUIRED_SLOTS:
        assigned_id = plate_eval.plate.get(slot)
        if assigned_id and assigned_id in by_id:
            slot_display_map[slot.value] = f"{by_id[assigned_id].name} ({assigned_id})"
        else:
            slot_display_map[slot.value] = f"{stack_eval.slots[slot].selected.name} (auto)"

    worker_model = (
        calc_res.worker_model_id
        or requirements.topology.worker_model_id
        or requirements.topology.primary_model_id
    )

    context = {
        "workload_name": requirements.workload_name,
        "pattern": requirements.topology.pattern.value,
        "primary_model_id": requirements.topology.primary_model_id,
        "worker_model_id": worker_model,
        "turns_per_request": requirements.topology.turns_per_request,
        "handoffs_per_request": min(4, requirements.topology.handoffs_per_request),
        "num_workers": requirements.topology.num_workers,
        "deployment_preference": requirements.deployment_preference.value,
        "data_residency": requirements.data_residency,
        "critique_max_tokens": MIN_CRITIQUE_MAX_TOKENS,
        "synthesis_max_tokens": MIN_SYNTHESIS_MAX_TOKENS,
        "system_prompt": customization.domain_system_prompt,
        "sample_test_cases": customization.sample_test_cases,
        "memory_component": slot_display_map[ProductionSlot.MEMORY_RETRIEVAL.value],
        "slots": slot_display_map,
    }

    env = Environment(
        loader=FileSystemLoader(str(template_path)),
        autoescape=False,
        keep_trailing_newline=True,
    )

    rendered_files: dict[str, str] = {}
    for j2_file in sorted(template_path.rglob("*.j2")):
        rel_j2 = j2_file.relative_to(template_path).as_posix()
        rel_target = rel_j2[: -len(".j2")]
        template = env.get_template(rel_j2)
        rendered_files[rel_target] = template.render(**context)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path, content in rendered_files.items():
            zf.writestr(rel_path, content.encode("utf-8"))

    return PrototypeBundle(
        zip_bytes=buf.getvalue(),
        files=rendered_files,
        template_dir=template_name,
        used_openrouter=used_openrouter,
        customization=customization,
        fallback_reason=fallback_reason,
    )
