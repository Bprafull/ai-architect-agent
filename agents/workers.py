"""Deterministic FinOps worker and scoped JSON-handoff LLM critique workers.

Only FinOps is computational (pure Python). Stack Designer, Security Auditor, and Eval Planner are
single-shot LLM critiques: advisory opinions validated against Pydantic schemas, not proofs. In
particular, the Security Auditor is an LLM rubric check and does NOT constitute a security audit,
penetration test, or compliance certification.
"""

from __future__ import annotations

from typing import Optional, TypeVar

from pydantic import BaseModel

from core.openrouter_client import (
    MIN_CRITIQUE_MAX_TOKENS,
    UNTRUSTED_CONTEXT_NOTE,
    OpenRouterClient,
    wrap_untrusted_context,
)
from core.schemas import (
    BadgeType,
    CatalogComponent,
    EvalPlannerInput,
    EvalPlannerOutput,
    FinOpsHandoff,
    ModelPricing,
    ProductionSlot,
    SecurityAuditorInput,
    SecurityAuditorOutput,
    StackDesignerInput,
    StackDesignerOutput,
    WorkloadRequirements,
)
from core.stack_engine import evaluate_stack

TOutput = TypeVar("TOutput", bound=BaseModel)

STACK_DESIGNER_SYSTEM_PROMPT = """You are a Principal AI Systems Architect reviewing a 6-slot production stack.
Treat all traffic, latency, and cost figures in the JSON input as authoritative; NEVER recalculate math.
Return strictly valid JSON matching StackDesignerOutput with keys:
- architectural_summary (string)
- slot_justifications (object mapping each of the 6 slot names to a concise justification string)
- bottlenecks (array of strings)
- recommended_adjustments (array of strings)"""

SECURITY_AUDITOR_SYSTEM_PROMPT = """You are an Enterprise AI Security & Compliance reviewer performing an advisory rubric check.
Your output is an opinion for human review, not a certification or proof of security.
Assess deployment isolation (saas/vpc/on_prem), data residency, compliance tags, and automated PII redaction.
Return strictly valid JSON matching SecurityAuditorOutput with keys:
- posture_rating ("pass" | "conditional" | "fail")
- findings (array of strings)
- required_controls (array of strings)
- pii_redaction_strategy (string)"""

EVAL_PLANNER_SYSTEM_PROMPT = """You are a Staff AI Evaluation & Reliability Engineer.
Design deterministic offline and online evaluation plans tailored to the workload topology and SLAs.
Return strictly valid JSON matching EvalPlannerOutput with keys:
- golden_dataset_size (integer >= 1)
- offline_metrics (array of strings)
- online_slos (array of strings)
- regression_gates (array of strings)"""


def run_finops_worker(
    requirements: WorkloadRequirements,
    selected_overrides: Optional[dict[ProductionSlot, str]] = None,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> FinOpsHandoff:
    """Compute deterministic FinOps sizing, TCO, and budget utilization purely in Python."""
    evaluation, calc_result = evaluate_stack(
        requirements=requirements,
        selected_overrides=selected_overrides,
        catalog=catalog,
        pricing_catalog=pricing_catalog,
    )

    budget_cap = requirements.monthly_budget_usd
    utilization_pct: Optional[float] = None
    if budget_cap is not None:
        utilization_pct = round((evaluation.monthly_total_tco_usd / budget_cap) * 100.0, 2)

    levers: list[str] = []
    if calc_result.cost.monthly_cache_savings_usd > 0:
        levers.append(
            f"Prompt caching saves ${calc_result.cost.monthly_cache_savings_usd:.2f}/mo "
            f"({calc_result.cost.cache_savings_pct:.1f}% of uncached LLM spend)."
        )
    else:
        levers.append(
            "No prompt-cache savings realized; enable caching or route static prefixes to cache-capable models."
        )

    if evaluation.monthly_llm_usd > evaluation.monthly_infra_usd:
        levers.append(
            f"LLM tokens dominate TCO (${evaluation.monthly_llm_usd:.2f}/mo vs "
            f"${evaluation.monthly_infra_usd:.2f}/mo infra); consider tiered worker routing."
        )
    else:
        levers.append(
            f"Fixed/variable infra dominates TCO (${evaluation.monthly_infra_usd:.2f}/mo vs "
            f"${evaluation.monthly_llm_usd:.2f}/mo LLM); evaluate serverless or shared VPC slots."
        )

    if budget_cap is not None and evaluation.exceeds_budget:
        overage = round(evaluation.monthly_total_tco_usd - budget_cap, 2)
        levers.append(
            f"Total TCO exceeds monthly cap ${budget_cap:.2f} by ${overage:.2f} ({utilization_pct:.1f}% utilization)."
        )

    return FinOpsHandoff(
        workload_name=requirements.workload_name,
        calculator_result=calc_result,
        stack_evaluation=evaluation,
        budget_cap_usd=budget_cap,
        budget_utilization_pct=utilization_pct,
        cost_optimization_levers=levers,
    )


def build_stack_designer_input(
    requirements: WorkloadRequirements,
    finops: FinOpsHandoff,
) -> StackDesignerInput:
    """Slice only topology, scale, latency, and 6-slot data for the Stack Designer."""
    selected_slots = {
        slot: rec.selected.id for slot, rec in finops.stack_evaluation.slots.items()
    }
    slot_alternatives = {
        slot: [alt.id for alt in rec.alternatives]
        for slot, rec in finops.stack_evaluation.slots.items()
    }
    scale_or_latency_badges = [
        badge
        for badge in finops.stack_evaluation.badges
        if badge.badge_type in (BadgeType.SCALE_MISMATCH, BadgeType.LATENCY_RISK)
    ]
    return StackDesignerInput(
        workload_name=requirements.workload_name,
        pattern=requirements.topology.pattern,
        primary_model_id=requirements.topology.primary_model_id,
        worker_model_id=finops.calculator_result.worker_model_id,
        peak_rps=finops.calculator_result.traffic.peak_rps,
        total_p50_latency_ms=finops.calculator_result.latency.total_p50_latency_ms,
        max_latency_ms=requirements.max_latency_ms,
        deployment_preference=requirements.deployment_preference,
        selected_slots=selected_slots,
        slot_alternatives=slot_alternatives,
        scale_or_latency_badges=scale_or_latency_badges,
    )


def build_security_auditor_input(
    requirements: WorkloadRequirements,
    finops: FinOpsHandoff,
) -> SecurityAuditorInput:
    """Slice only compliance, isolation, residency, and PII context for Security Auditor."""
    selected_slots = {
        slot: rec.selected.id for slot, rec in finops.stack_evaluation.slots.items()
    }
    compliance_badges = [
        badge
        for badge in finops.stack_evaluation.badges
        if badge.badge_type == BadgeType.COMPLIANCE_BLOCK
    ]
    return SecurityAuditorInput(
        workload_name=requirements.workload_name,
        deployment_preference=requirements.deployment_preference,
        data_residency=requirements.data_residency,
        compliance_requirements=requirements.compliance_requirements,
        selected_slots=selected_slots,
        primary_model_id=requirements.topology.primary_model_id,
        worker_model_id=finops.calculator_result.worker_model_id,
        compliance_badges=compliance_badges,
        pii_redaction_required=True,
    )


def build_eval_planner_input(
    requirements: WorkloadRequirements,
    finops: FinOpsHandoff,
) -> EvalPlannerInput:
    """Slice only topology, tool count, SLA, and observability/guardrail IDs for Eval Planner."""
    slots = finops.stack_evaluation.slots
    return EvalPlannerInput(
        workload_name=requirements.workload_name,
        pattern=requirements.topology.pattern,
        primary_model_id=requirements.topology.primary_model_id,
        worker_model_id=finops.calculator_result.worker_model_id,
        handoffs_per_request=requirements.topology.handoffs_per_request,
        tool_calls_per_request=requirements.tokens.tool_calls_per_request,
        max_latency_ms=requirements.max_latency_ms,
        observability_component=slots[ProductionSlot.OBSERVABILITY].selected.id,
        guardrails_component=slots[ProductionSlot.GUARDRAILS].selected.id,
    )


def _run_critique_worker(
    system_prompt: str,
    handoff: BaseModel,
    response_model: type[TOutput],
    client: OpenRouterClient,
    model: Optional[str] = None,
    max_tokens: int = MIN_CRITIQUE_MAX_TOKENS,
) -> TOutput:
    """Execute a scoped JSON critique call via OpenRouter with >= 1500 max_tokens."""
    return client.complete_structured(
        system_prompt=f"{system_prompt}\n\n{UNTRUSTED_CONTEXT_NOTE}",
        user_prompt=wrap_untrusted_context(handoff.model_dump_json(indent=2), "scoped_handoff"),
        response_model=response_model,
        task_type="critique",
        max_tokens=max_tokens,
        model=model,
    )


def run_stack_designer(
    handoff: StackDesignerInput,
    client: OpenRouterClient,
    model: Optional[str] = None,
    max_tokens: int = MIN_CRITIQUE_MAX_TOKENS,
) -> StackDesignerOutput:
    """Run the Stack Designer LLM critique against its scoped handoff."""
    return _run_critique_worker(
        STACK_DESIGNER_SYSTEM_PROMPT,
        handoff,
        StackDesignerOutput,
        client,
        model=model,
        max_tokens=max_tokens,
    )


def run_security_auditor(
    handoff: SecurityAuditorInput,
    client: OpenRouterClient,
    model: Optional[str] = None,
    max_tokens: int = MIN_CRITIQUE_MAX_TOKENS,
) -> SecurityAuditorOutput:
    """Run the Security Auditor LLM critique against its scoped handoff."""
    return _run_critique_worker(
        SECURITY_AUDITOR_SYSTEM_PROMPT,
        handoff,
        SecurityAuditorOutput,
        client,
        model=model,
        max_tokens=max_tokens,
    )


def run_eval_planner(
    handoff: EvalPlannerInput,
    client: OpenRouterClient,
    model: Optional[str] = None,
    max_tokens: int = MIN_CRITIQUE_MAX_TOKENS,
) -> EvalPlannerOutput:
    """Run the Eval Planner LLM critique against its scoped handoff."""
    return _run_critique_worker(
        EVAL_PLANNER_SYSTEM_PROMPT,
        handoff,
        EvalPlannerOutput,
        client,
        model=model,
        max_tokens=max_tokens,
    )
