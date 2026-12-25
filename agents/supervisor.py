"""Supervisor coordinator: deterministic FinOps, parallel one-shot LLM critiques, gate, synthesis.

What this module actually does (scoping, not an autonomous agent runtime):
1. Runs the FinOps worker as plain deterministic Python (no LLM).
2. Fans out three independent one-shot OpenRouter critiques (Stack Designer, Security Auditor,
   Eval Planner) via ThreadPoolExecutor. Workers do not call tools, loop, or talk to each other.
3. Runs a deterministic verification gate, then one optional synthesis call.

`max_handoffs` is an arithmetic assertion on the fixed plan size (1 FinOps + 3 critiques <= 4),
not a dynamic routing limit. The Security Auditor is an LLM rubric check, not security proof.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from core.calculator import load_pricing_catalog
from core.openrouter_client import (
    MIN_CRITIQUE_MAX_TOKENS,
    MIN_SYNTHESIS_MAX_TOKENS,
    UNTRUSTED_CONTEXT_NOTE,
    OpenRouterClient,
    wrap_untrusted_context,
)
from core.schemas import (
    ArchitectureBlueprint,
    ArchitecturePattern,
    BadgeSeverity,
    BadgeType,
    CatalogComponent,
    DeploymentPreference,
    EvalPlannerOutput,
    FinOpsHandoff,
    ModelPricing,
    ProductionSlot,
    SecurityAuditorOutput,
    StackDesignerOutput,
    SupervisorRunResult,
    VerificationGateResult,
    VerificationViolation,
    WorkloadRequirements,
)
from agents.workers import (
    build_eval_planner_input,
    build_security_auditor_input,
    build_stack_designer_input,
    run_eval_planner,
    run_finops_worker,
    run_security_auditor,
    run_stack_designer,
)

MAX_HANDOFFS = 4

SUPERVISOR_SYNTHESIS_SYSTEM_PROMPT = """You are the Chief AI Architect synthesizing a verified production blueprint.
All financial and latency numbers from FinOps are authoritative; NEVER alter or recalculate math.
Return strictly valid JSON matching ArchitectureBlueprint with keys:
- workload_name (string)
- executive_summary (string)
- architecture_decisions (array of strings)
- risk_register (array of strings)
- rollout_phases (array of strings)
- finops_summary (string)"""


def _supports_vpc_or_local(modes: list[str]) -> bool:
    return "vpc" in modes or "on_prem" in modes


def run_verification_gate(
    requirements: WorkloadRequirements,
    finops: FinOpsHandoff,
    security_audit: SecurityAuditorOutput,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> VerificationGateResult:
    """Run deterministic policy checks (budget cap, VPC/on-prem isolation, blockers) pre-synthesis."""
    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()
    violations: list[VerificationViolation] = []
    checked_rules = [
        "budget_cap",
        "vpc_isolation",
        "on_prem_isolation",
        "stack_blockers",
        "security_posture",
    ]

    evaluation = finops.stack_evaluation

    if (
        requirements.monthly_budget_usd is not None
        and evaluation.monthly_total_tco_usd > requirements.monthly_budget_usd
    ):
        violations.append(
            VerificationViolation(
                code="BUDGET_CAP_EXCEEDED",
                severity=BadgeSeverity.BLOCKER,
                blocking=True,
                message=(
                    f"Monthly total TCO ${evaluation.monthly_total_tco_usd:.2f} exceeds "
                    f"budget cap ${requirements.monthly_budget_usd:.2f}."
                ),
            )
        )

    if requirements.deployment_preference == DeploymentPreference.VPC:
        for slot, rec in evaluation.slots.items():
            if not _supports_vpc_or_local(rec.selected.deployment_modes):
                violations.append(
                    VerificationViolation(
                        code="VPC_ISOLATION_VIOLATION",
                        severity=BadgeSeverity.BLOCKER,
                        blocking=True,
                        message=(
                            f"Slot '{slot.value}' component '{rec.selected.id}' "
                            f"supports {rec.selected.deployment_modes}, violating VPC isolation."
                        ),
                    )
                )
        for model_id in _active_model_ids(requirements):
            model = models.get(model_id)
            if model and not _supports_vpc_or_local(model.deployment_modes):
                violations.append(
                    VerificationViolation(
                        code="VPC_ISOLATION_VIOLATION",
                        severity=BadgeSeverity.BLOCKER,
                        blocking=True,
                        message=(
                            f"Model '{model.model_id}' supports {model.deployment_modes}, "
                            f"violating VPC isolation."
                        ),
                    )
                )

    if requirements.deployment_preference == DeploymentPreference.ON_PREM:
        for slot, rec in evaluation.slots.items():
            if "on_prem" not in rec.selected.deployment_modes:
                violations.append(
                    VerificationViolation(
                        code="ON_PREM_ISOLATION_VIOLATION",
                        severity=BadgeSeverity.BLOCKER,
                        blocking=True,
                        message=(
                            f"Slot '{slot.value}' component '{rec.selected.id}' lacks on_prem support."
                        ),
                    )
                )
        for model_id in _active_model_ids(requirements):
            model = models.get(model_id)
            if model and "on_prem" not in model.deployment_modes:
                violations.append(
                    VerificationViolation(
                        code="ON_PREM_ISOLATION_VIOLATION",
                        severity=BadgeSeverity.BLOCKER,
                        blocking=True,
                        message=f"Model '{model.model_id}' lacks on_prem support.",
                    )
                )

    for badge in evaluation.badges:
        if badge.severity == BadgeSeverity.BLOCKER:
            code_map = {
                BadgeType.COMPLIANCE_BLOCK: "COMPLIANCE_BLOCK",
                BadgeType.LATENCY_RISK: "LATENCY_BLOCKER",
                BadgeType.SCALE_MISMATCH: "SCALE_BLOCKER",
            }
            violations.append(
                VerificationViolation(
                    code=code_map[badge.badge_type],
                    severity=BadgeSeverity.BLOCKER,
                    blocking=True,
                    message=f"[{badge.slot.value}] {badge.component_id}: {badge.reason}",
                )
            )

    if security_audit.posture_rating == "fail":
        violations.append(
            VerificationViolation(
                code="SECURITY_AUDIT_FAIL",
                severity=BadgeSeverity.BLOCKER,
                blocking=True,
                message="Security Auditor rated the architecture posture as 'fail'.",
            )
        )

    passed = not any(v.blocking for v in violations)
    return VerificationGateResult(
        passed=passed,
        violations=violations,
        checked_rules=checked_rules,
    )


def _active_model_ids(requirements: WorkloadRequirements) -> list[str]:
    ids = [requirements.topology.primary_model_id]
    if (
        requirements.topology.pattern == ArchitecturePattern.SUPERVISOR_WORKERS
        and requirements.topology.worker_model_id
        and requirements.topology.worker_model_id != requirements.topology.primary_model_id
    ):
        ids.append(requirements.topology.worker_model_id)
    return ids


def synthesize_blueprint(
    requirements: WorkloadRequirements,
    finops: FinOpsHandoff,
    stack_design: StackDesignerOutput,
    security_audit: SecurityAuditorOutput,
    eval_plan: EvalPlannerOutput,
    client: OpenRouterClient,
    model: Optional[str] = None,
    max_tokens: int = MIN_SYNTHESIS_MAX_TOKENS,
) -> ArchitectureBlueprint:
    """Synthesize final ArchitectureBlueprint JSON via OpenRouter with max_tokens >= 4096."""
    synthesis_payload = {
        "workload_name": requirements.workload_name,
        "finops": {
            "monthly_llm_usd": finops.stack_evaluation.monthly_llm_usd,
            "monthly_infra_usd": finops.stack_evaluation.monthly_infra_usd,
            "monthly_total_tco_usd": finops.stack_evaluation.monthly_total_tco_usd,
            "peak_rps": finops.calculator_result.traffic.peak_rps,
            "peak_tpm": finops.calculator_result.traffic.peak_tpm,
            "total_p50_latency_ms": finops.calculator_result.latency.total_p50_latency_ms,
            "cost_optimization_levers": finops.cost_optimization_levers,
        },
        "stack_design": stack_design.model_dump(mode="json"),
        "security_audit": security_audit.model_dump(mode="json"),
        "eval_plan": eval_plan.model_dump(mode="json"),
    }
    return client.complete_structured(
        system_prompt=f"{SUPERVISOR_SYNTHESIS_SYSTEM_PROMPT}\n\n{UNTRUSTED_CONTEXT_NOTE}",
        user_prompt=wrap_untrusted_context(json.dumps(synthesis_payload, indent=2), "synthesis_payload"),
        response_model=ArchitectureBlueprint,
        task_type="synthesis",
        max_tokens=max_tokens,
        model=model,
    )


def run_supervisor(
    requirements: WorkloadRequirements,
    client: OpenRouterClient,
    selected_overrides: Optional[dict[ProductionSlot, str]] = None,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
    worker_model: Optional[str] = None,
    synthesis_model: Optional[str] = None,
    critique_max_tokens: int = MIN_CRITIQUE_MAX_TOKENS,
    synthesis_max_tokens: int = MIN_SYNTHESIS_MAX_TOKENS,
    max_handoffs: int = MAX_HANDOFFS,
) -> SupervisorRunResult:
    """Orchestrate FinOps (deterministic) + 3 parallel workers + gate + gated synthesis."""
    if max_handoffs < 1 or max_handoffs > MAX_HANDOFFS:
        raise ValueError(f"max_handoffs must be between 1 and {MAX_HANDOFFS}; got {max_handoffs}.")

    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()

    # 1. FinOps runs deterministically in Python (no LLM involvement).
    finops = run_finops_worker(
        requirements=requirements,
        selected_overrides=selected_overrides,
        catalog=catalog,
        pricing_catalog=models,
    )
    handoff_log = ["finops:deterministic_python"]

    # 2. Build scoped JSON handoffs and run 3 critique workers in parallel via ThreadPoolExecutor.
    stack_input = build_stack_designer_input(requirements, finops)
    security_input = build_security_auditor_input(requirements, finops)
    eval_input = build_eval_planner_input(requirements, finops)

    # Arithmetic assertion on the fixed plan (1 deterministic + 3 one-shot critiques), not dynamic routing.
    planned_handoffs = len(handoff_log) + 3
    if planned_handoffs > max_handoffs:
        raise ValueError(
            f"Planned handoffs ({planned_handoffs}) exceed max_handoffs ({max_handoffs})."
        )

    with ThreadPoolExecutor(max_workers=3) as executor:
        stack_future = executor.submit(
            run_stack_designer, stack_input, client, worker_model, critique_max_tokens
        )
        security_future = executor.submit(
            run_security_auditor, security_input, client, worker_model, critique_max_tokens
        )
        eval_future = executor.submit(
            run_eval_planner, eval_input, client, worker_model, critique_max_tokens
        )

        stack_design = stack_future.result()
        security_audit = security_future.result()
        eval_plan = eval_future.result()

    handoff_log.extend(
        [
            "stack_designer:openrouter_critique",
            "security_auditor:openrouter_critique",
            "eval_planner:openrouter_critique",
        ]
    )

    # 3. Deterministic verification gate before Supervisor synthesis.
    gate = run_verification_gate(
        requirements=requirements,
        finops=finops,
        security_audit=security_audit,
        pricing_catalog=models,
    )

    # 4. Synthesize blueprint only if verification gate passed.
    blueprint: Optional[ArchitectureBlueprint] = None
    synthesis_executed = False
    if gate.passed:
        blueprint = synthesize_blueprint(
            requirements=requirements,
            finops=finops,
            stack_design=stack_design,
            security_audit=security_audit,
            eval_plan=eval_plan,
            client=client,
            model=synthesis_model,
            max_tokens=synthesis_max_tokens,
        )
        synthesis_executed = True

    return SupervisorRunResult(
        handoff_count=len(handoff_log),
        handoff_log=handoff_log,
        finops=finops,
        stack_design=stack_design,
        security_audit=security_audit,
        eval_plan=eval_plan,
        verification_gate=gate,
        synthesis_executed=synthesis_executed,
        blueprint=blueprint,
    )
