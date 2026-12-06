"""Deterministic 6-slot stack matching, TCO calculation, and compatibility badge engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from core.calculator import calculate_workload, load_pricing_catalog
from core.schemas import (
    ArchitecturePattern,
    BadgeSeverity,
    BadgeType,
    CalculatorResult,
    CatalogComponent,
    CompatibilityBadge,
    DeploymentPreference,
    ModelPricing,
    ProductionSlot,
    SlotRecommendation,
    StackEvaluation,
    WorkloadRequirements,
)

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "catalog.json"
REQUIRED_SLOTS: tuple[ProductionSlot, ...] = tuple(ProductionSlot)


def load_catalog(path: Optional[Path] = None) -> list[CatalogComponent]:
    """Load catalog components from knowledge/catalog.json."""
    target = path or DEFAULT_CATALOG_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [CatalogComponent.model_validate(item) for item in raw.get("components", [])]


def _slot_monthly_cost(component: CatalogComponent, monthly_requests: int) -> float:
    """Compute monthly infrastructure cost for a single slot component."""
    variable_cost = (monthly_requests / 1000.0) * component.per_1k_requests_usd
    return round(component.base_monthly_usd + variable_cost, 2)


def _supports_deployment(modes: list[str], preference: DeploymentPreference) -> bool:
    """Check whether a component or model satisfies the target isolation boundary."""
    if preference == DeploymentPreference.ON_PREM:
        return "on_prem" in modes
    if preference == DeploymentPreference.VPC:
        return "vpc" in modes or "on_prem" in modes
    return True


def _supports_residency(supported_regions: list[str], required_region: str) -> bool:
    """Check whether a component or model satisfies the workload data residency."""
    if required_region == "GLOBAL":
        return True
    return required_region in supported_regions or "LOCAL" in supported_regions


def _check_component_compliance(
    component: CatalogComponent,
    requirements: WorkloadRequirements,
) -> list[CompatibilityBadge]:
    """Evaluate compliance, deployment boundary, and residency rules for a component."""
    badges: list[CompatibilityBadge] = []

    missing_standards = [
        std
        for std in requirements.compliance_requirements
        if std not in component.compliance_supported
    ]
    if missing_standards:
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.COMPLIANCE_BLOCK,
                severity=BadgeSeverity.BLOCKER,
                slot=component.slot,
                component_id=component.id,
                component_name=component.name,
                reason=f"Missing required compliance standard(s): {', '.join(missing_standards)}.",
            )
        )

    if not _supports_deployment(component.deployment_modes, requirements.deployment_preference):
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.COMPLIANCE_BLOCK,
                severity=BadgeSeverity.BLOCKER,
                slot=component.slot,
                component_id=component.id,
                component_name=component.name,
                reason=(
                    f"Deployment mode {component.deployment_modes} does not satisfy "
                    f"'{requirements.deployment_preference.value}' isolation."
                ),
            )
        )

    if not _supports_residency(component.data_residency, requirements.data_residency):
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.COMPLIANCE_BLOCK,
                severity=BadgeSeverity.BLOCKER,
                slot=component.slot,
                component_id=component.id,
                component_name=component.name,
                reason=(
                    f"Data residency {component.data_residency} does not satisfy "
                    f"'{requirements.data_residency}' residency."
                ),
            )
        )

    return badges


def _check_model_compliance(
    model: ModelPricing,
    role_label: str,
    requirements: WorkloadRequirements,
) -> list[CompatibilityBadge]:
    """Evaluate model-level compliance, isolation, and residency on the LLM Gateway slot."""
    badges: list[CompatibilityBadge] = []

    missing_standards = [
        std for std in requirements.compliance_requirements if std not in model.compliance_tags
    ]
    if missing_standards:
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.COMPLIANCE_BLOCK,
                severity=BadgeSeverity.BLOCKER,
                slot=ProductionSlot.LLM_GATEWAY,
                component_id=model.model_id,
                component_name=f"{role_label} ({model.display_name})",
                reason=f"Model lacks compliance tag(s): {', '.join(missing_standards)}.",
            )
        )

    if not _supports_deployment(model.deployment_modes, requirements.deployment_preference):
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.COMPLIANCE_BLOCK,
                severity=BadgeSeverity.BLOCKER,
                slot=ProductionSlot.LLM_GATEWAY,
                component_id=model.model_id,
                component_name=f"{role_label} ({model.display_name})",
                reason=(
                    f"Model deployment {model.deployment_modes} violates "
                    f"'{requirements.deployment_preference.value}' requirement."
                ),
            )
        )

    if not _supports_residency(model.data_residency, requirements.data_residency):
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.COMPLIANCE_BLOCK,
                severity=BadgeSeverity.BLOCKER,
                slot=ProductionSlot.LLM_GATEWAY,
                component_id=model.model_id,
                component_name=f"{role_label} ({model.display_name})",
                reason=(
                    f"Model residency {model.data_residency} violates "
                    f"'{requirements.data_residency}' requirement."
                ),
            )
        )

    return badges


def _check_component_scale(
    component: CatalogComponent,
    peak_rps: float,
    requirements: WorkloadRequirements,
) -> list[CompatibilityBadge]:
    """Evaluate capacity ceiling, minimum threshold, and multi-agent topology support."""
    badges: list[CompatibilityBadge] = []

    if peak_rps > component.max_rps:
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.SCALE_MISMATCH,
                severity=BadgeSeverity.BLOCKER,
                slot=component.slot,
                component_id=component.id,
                component_name=component.name,
                reason=f"Peak load {peak_rps:.2f} RPS exceeds component ceiling {component.max_rps:.2f} RPS.",
            )
        )
    elif peak_rps > 0.8 * component.max_rps:
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.SCALE_MISMATCH,
                severity=BadgeSeverity.WARNING,
                slot=component.slot,
                component_id=component.id,
                component_name=component.name,
                reason=(
                    f"Peak load {peak_rps:.2f} RPS exceeds 80% of ceiling "
                    f"({component.max_rps:.2f} RPS)."
                ),
            )
        )

    if peak_rps < component.min_rps:
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.SCALE_MISMATCH,
                severity=BadgeSeverity.WARNING,
                slot=component.slot,
                component_id=component.id,
                component_name=component.name,
                reason=(
                    f"Component is over-provisioned for {peak_rps:.2f} peak RPS "
                    f"(minimum target {component.min_rps:.2f} RPS)."
                ),
            )
        )

    if (
        component.slot == ProductionSlot.ORCHESTRATION
        and requirements.topology.pattern == ArchitecturePattern.SUPERVISOR_WORKERS
        and not component.supports_multi_agent
    ):
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.SCALE_MISMATCH,
                severity=BadgeSeverity.WARNING,
                slot=component.slot,
                component_id=component.id,
                component_name=component.name,
                reason="Component does not natively support supervisor+workers orchestration.",
            )
        )

    return badges


def _check_model_scale(
    model: ModelPricing,
    role_label: str,
    calc_result: CalculatorResult,
) -> list[CompatibilityBadge]:
    """Check whether peak RPM or peak TPM exceeds the model's provider quota."""
    badges: list[CompatibilityBadge] = []
    peak_rpm = calc_result.traffic.peak_rps * 60.0
    if peak_rpm > model.max_rpm:
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.SCALE_MISMATCH,
                severity=BadgeSeverity.BLOCKER,
                slot=ProductionSlot.LLM_GATEWAY,
                component_id=model.model_id,
                component_name=f"{role_label} ({model.display_name})",
                reason=f"Peak {peak_rpm:.1f} RPM exceeds model limit {model.max_rpm} RPM.",
            )
        )
    if calc_result.traffic.peak_tpm > model.max_tpm:
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.SCALE_MISMATCH,
                severity=BadgeSeverity.BLOCKER,
                slot=ProductionSlot.LLM_GATEWAY,
                component_id=model.model_id,
                component_name=f"{role_label} ({model.display_name})",
                reason=(
                    f"Peak {calc_result.traffic.peak_tpm:.0f} TPM exceeds model limit "
                    f"{model.max_tpm} TPM."
                ),
            )
        )
    return badges


def _check_latency_badges(
    selected_by_slot: dict[ProductionSlot, CatalogComponent],
    calc_result: CalculatorResult,
    requirements: WorkloadRequirements,
) -> list[CompatibilityBadge]:
    """Evaluate per-component overhead and end-to-end latency SLA budgets."""
    badges: list[CompatibilityBadge] = []

    for slot, component in selected_by_slot.items():
        if component.latency_overhead_ms > 0.25 * requirements.max_latency_ms:
            badges.append(
                CompatibilityBadge(
                    badge_type=BadgeType.LATENCY_RISK,
                    severity=BadgeSeverity.WARNING,
                    slot=slot,
                    component_id=component.id,
                    component_name=component.name,
                    reason=(
                        f"Component adds {component.latency_overhead_ms:.0f}ms overhead "
                        f"(>25% of {requirements.max_latency_ms:.0f}ms SLA)."
                    ),
                )
            )

    heaviest_slot, heaviest_comp = max(
        selected_by_slot.items(), key=lambda pair: pair[1].latency_overhead_ms
    )
    p50 = calc_result.latency.total_p50_latency_ms
    p95 = calc_result.latency.estimated_p95_latency_ms
    sla = requirements.max_latency_ms

    if p50 > sla:
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.LATENCY_RISK,
                severity=BadgeSeverity.BLOCKER,
                slot=heaviest_slot,
                component_id=heaviest_comp.id,
                component_name=heaviest_comp.name,
                reason=f"Estimated P50 latency {p50:.0f}ms exceeds SLA {sla:.0f}ms.",
            )
        )
    elif p95 > sla:
        badges.append(
            CompatibilityBadge(
                badge_type=BadgeType.LATENCY_RISK,
                severity=BadgeSeverity.WARNING,
                slot=heaviest_slot,
                component_id=heaviest_comp.id,
                component_name=heaviest_comp.name,
                reason=f"Estimated P95 latency {p95:.0f}ms exceeds SLA {sla:.0f}ms.",
            )
        )

    return badges


def _candidate_score(
    component: CatalogComponent,
    requirements: WorkloadRequirements,
    peak_rps: float,
    monthly_requests: int,
) -> tuple[int, int, float, float]:
    """Rank candidates by fewest blockers, fewest warnings, lowest monthly cost, lowest latency."""
    badges = _check_component_compliance(component, requirements) + _check_component_scale(
        component, peak_rps, requirements
    )
    blockers = sum(1 for badge in badges if badge.severity == BadgeSeverity.BLOCKER)
    warnings = sum(1 for badge in badges if badge.severity == BadgeSeverity.WARNING)
    monthly_cost = _slot_monthly_cost(component, monthly_requests)
    return (blockers, warnings, monthly_cost, component.latency_overhead_ms)


def evaluate_stack(
    requirements: WorkloadRequirements,
    selected_overrides: Optional[dict[ProductionSlot, str]] = None,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> tuple[StackEvaluation, CalculatorResult]:
    """Select/evaluate all 6 production slots, compute TCO, and emit compatibility badges."""
    components = catalog if catalog is not None else load_catalog()
    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()
    overrides = selected_overrides or {}

    by_slot: dict[ProductionSlot, list[CatalogComponent]] = {slot: [] for slot in REQUIRED_SLOTS}
    by_id: dict[str, CatalogComponent] = {}
    for comp in components:
        by_slot[comp.slot].append(comp)
        by_id[comp.id] = comp

    for slot in REQUIRED_SLOTS:
        if not by_slot[slot]:
            raise ValueError(f"Catalog has no candidates for required slot '{slot.value}'.")

    # Initial workload sizing (without stack overhead yet) gives peak_rps and monthly_requests.
    base_calc = calculate_workload(
        requirements, stack_overhead_ms=0.0, pricing_catalog=models
    )
    peak_rps = base_calc.traffic.peak_rps
    monthly_requests = base_calc.traffic.monthly_requests

    selected_by_slot: dict[ProductionSlot, CatalogComponent] = {}
    alternatives_by_slot: dict[ProductionSlot, list[CatalogComponent]] = {}

    for slot in REQUIRED_SLOTS:
        candidates = sorted(
            by_slot[slot],
            key=lambda c: _candidate_score(c, requirements, peak_rps, monthly_requests),
        )
        if slot in overrides:
            override_id = overrides[slot]
            if override_id not in by_id or by_id[override_id].slot != slot:
                raise ValueError(
                    f"Invalid override '{override_id}' for slot '{slot.value}'."
                )
            chosen = by_id[override_id]
        else:
            chosen = candidates[0]

        selected_by_slot[slot] = chosen
        alternatives_by_slot[slot] = [c for c in candidates if c.id != chosen.id]

    total_overhead_ms = round(
        sum(comp.latency_overhead_ms for comp in selected_by_slot.values()), 2
    )
    final_calc = calculate_workload(
        requirements, stack_overhead_ms=total_overhead_ms, pricing_catalog=models
    )

    all_badges: list[CompatibilityBadge] = []
    slot_badges_map: dict[ProductionSlot, list[CompatibilityBadge]] = {
        slot: [] for slot in REQUIRED_SLOTS
    }

    for slot, component in selected_by_slot.items():
        comp_badges = _check_component_compliance(component, requirements) + _check_component_scale(
            component, peak_rps, requirements
        )
        slot_badges_map[slot].extend(comp_badges)
        all_badges.extend(comp_badges)

    primary_model = models[requirements.topology.primary_model_id]
    model_badges = _check_model_compliance(
        primary_model, "Primary Model", requirements
    ) + _check_model_scale(primary_model, "Primary Model", final_calc)
    if (
        requirements.topology.pattern == ArchitecturePattern.SUPERVISOR_WORKERS
        and final_calc.worker_model_id
        and final_calc.worker_model_id != primary_model.model_id
    ):
        worker_model = models[final_calc.worker_model_id]
        model_badges.extend(
            _check_model_compliance(worker_model, "Worker Model", requirements)
        )
        model_badges.extend(_check_model_scale(worker_model, "Worker Model", final_calc))

    slot_badges_map[ProductionSlot.LLM_GATEWAY].extend(model_badges)
    all_badges.extend(model_badges)

    latency_badges = _check_latency_badges(selected_by_slot, final_calc, requirements)
    for badge in latency_badges:
        slot_badges_map[badge.slot].append(badge)
        all_badges.append(badge)

    slot_recommendations: dict[ProductionSlot, SlotRecommendation] = {}
    monthly_infra_usd = 0.0
    for slot in REQUIRED_SLOTS:
        comp = selected_by_slot[slot]
        slot_cost = _slot_monthly_cost(comp, monthly_requests)
        monthly_infra_usd += slot_cost
        slot_recommendations[slot] = SlotRecommendation(
            slot=slot,
            selected=comp,
            alternatives=alternatives_by_slot[slot],
            monthly_slot_cost_usd=slot_cost,
            badges=slot_badges_map[slot],
        )

    monthly_infra_usd = round(monthly_infra_usd, 2)
    monthly_llm_usd = final_calc.cost.monthly_llm_usd
    eval_judge_monthly_usd = final_calc.cost.eval_judge_monthly_usd
    monthly_total_tco_usd = round(
        monthly_infra_usd + monthly_llm_usd + eval_judge_monthly_usd, 2
    )

    exceeds_budget = (
        requirements.monthly_budget_usd is not None
        and monthly_total_tco_usd > requirements.monthly_budget_usd
    )
    has_compliance_block = any(
        b.badge_type == BadgeType.COMPLIANCE_BLOCK for b in all_badges
    )
    has_latency_risk = any(b.badge_type == BadgeType.LATENCY_RISK for b in all_badges)
    has_scale_mismatch = any(b.badge_type == BadgeType.SCALE_MISMATCH for b in all_badges)
    is_production_ready = not any(
        b.severity == BadgeSeverity.BLOCKER for b in all_badges
    )

    evaluation = StackEvaluation(
        slots=slot_recommendations,
        badges=all_badges,
        has_compliance_block=has_compliance_block,
        has_latency_risk=has_latency_risk,
        has_scale_mismatch=has_scale_mismatch,
        total_stack_overhead_ms=total_overhead_ms,
        monthly_infra_usd=monthly_infra_usd,
        monthly_llm_usd=monthly_llm_usd,
        eval_judge_monthly_usd=eval_judge_monthly_usd,
        monthly_total_tco_usd=monthly_total_tco_usd,
        exceeds_budget=exceeds_budget,
        is_production_ready=is_production_ready,
    )
    return evaluation, final_calc
