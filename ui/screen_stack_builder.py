"""Interactive 6-slot Stack Builder screen and deterministic plate helpers."""

from __future__ import annotations

import os
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from core.calculator import P95_LATENCY_MULTIPLIER, calculate_workload, load_pricing_catalog
from core.openrouter_client import (
    MIN_CRITIQUE_MAX_TOKENS,
    OpenRouterClient,
    OpenRouterConfigError,
    OpenRouterResponseError,
)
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
    StackEvaluation,
    TopologyConfig,
    WorkloadRequirements,
)
from core.stack_engine import (
    REQUIRED_SLOTS,
    _check_component_compliance,
    _check_component_scale,
    _slot_monthly_cost,
    evaluate_stack,
    load_catalog,
)
from ui.screen_workbench import build_default_requirements

PLATE_CRITIQUE_SYSTEM_PROMPT = """You are a Principal AI Infrastructure Reviewer critiquing a user's 6-slot Stack Builder plate.
Treat all cost, RPS, latency, and badge values in the JSON input as authoritative; NEVER recalculate math.
Return strictly valid JSON matching PlateCritiqueOutput with keys:
- verdict ("ready" | "needs_changes" | "blocked")
- summary (string)
- strengths (array of strings)
- risks (array of strings)
- recommended_swaps (array of strings)"""


class ComponentCardView(BaseModel):
    """View-model for one component card in the 3-column Stack Builder grid."""

    component: CatalogComponent
    is_selected: bool
    is_blocked: bool = False
    slot_monthly_cost_usd: float
    cost_delta_usd: float
    cost_delta_label: str
    badges: list[CompatibilityBadge] = Field(default_factory=list)
    badge_types: list[BadgeType] = Field(default_factory=list)


class PlateEvaluation(BaseModel):
    """Deterministic readiness and TCO state for the current Stack Builder plate."""

    plate: dict[ProductionSlot, Optional[str]]
    populated_slots: int
    total_slots: int = len(REQUIRED_SLOTS)
    missing_slots: list[ProductionSlot] = Field(default_factory=list)
    prod_ready: bool
    status_label: str
    block_reasons: list[str] = Field(default_factory=list)
    badges: list[CompatibilityBadge] = Field(default_factory=list)
    monthly_infra_usd: float
    monthly_llm_usd: float
    monthly_total_tco_usd: float
    total_overhead_ms: float
    total_p50_latency_ms: float
    stack_evaluation: Optional[StackEvaluation] = None
    calculator_result: Optional[CalculatorResult] = None


class PlateCritiqueOutput(BaseModel):
    """Structured OpenRouter critique returned by Critique My Plate."""

    verdict: Literal["ready", "needs_changes", "blocked"]
    summary: str
    strengths: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    recommended_swaps: list[str] = Field(default_factory=list)


def format_cost_delta(delta_usd: float) -> str:
    """Format monthly cost delta as +$X/mo or -$X/mo."""
    if delta_usd >= 0:
        return f"+${delta_usd:,.2f}/mo"
    return f"-${abs(delta_usd):,.2f}/mo"


def build_plate_for_preset(
    preset: Literal["option_a", "empty"],
    requirements: WorkloadRequirements,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> dict[ProductionSlot, Optional[str]]:
    """Return a 6-slot plate pre-filled with Option A or cleared for Start Empty."""
    if preset == "empty":
        return {slot: None for slot in REQUIRED_SLOTS}

    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()
    components = catalog if catalog is not None else load_catalog()
    fast_model = (
        "google/gemini-2.5-flash"
        if "google/gemini-2.5-flash" in models
        else requirements.topology.primary_model_id
    )
    option_a_req = requirements.model_copy(
        update={
            "topology": TopologyConfig(
                pattern=ArchitecturePattern.SINGLE_AGENT,
                primary_model_id=fast_model,
                turns_per_request=max(1, min(2, requirements.topology.turns_per_request)),
            )
        }
    )
    evaluation, _ = evaluate_stack(
        option_a_req,
        catalog=components,
        pricing_catalog=models,
    )
    return {slot: evaluation.slots[slot].selected.id for slot in REQUIRED_SLOTS}


def apply_topology_switch(
    requirements: WorkloadRequirements,
    pattern: ArchitecturePattern,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> WorkloadRequirements:
    """Return updated WorkloadRequirements when switching Single Agent vs Supervisor+Workers."""
    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()
    worker_id = requirements.topology.worker_model_id
    if pattern == ArchitecturePattern.SUPERVISOR_WORKERS and not worker_id:
        worker_id = (
            "anthropic/claude-haiku-4.5"
            if "anthropic/claude-haiku-4.5" in models
            else requirements.topology.primary_model_id
        )
    updated_topology = requirements.topology.model_copy(
        update={"pattern": pattern, "worker_model_id": worker_id}
    )
    return requirements.model_copy(update={"topology": updated_topology})


def build_component_cards(
    requirements: WorkloadRequirements,
    plate: dict[ProductionSlot, Optional[str]],
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> list[ComponentCardView]:
    """Build compatibility badges and instant +$X/mo cost deltas for every catalog component."""
    components = catalog if catalog is not None else load_catalog()
    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()
    by_id = {comp.id: comp for comp in components}

    base_calc = calculate_workload(requirements, stack_overhead_ms=0.0, pricing_catalog=models)
    peak_rps = base_calc.traffic.peak_rps
    monthly_requests = base_calc.traffic.monthly_requests
    base_llm_ms = base_calc.latency.llm_latency_ms

    current_overhead = sum(
        by_id[comp_id].latency_overhead_ms
        for comp_id in plate.values()
        if comp_id and comp_id in by_id
    )

    cards: list[ComponentCardView] = []
    for comp in components:
        current_slot_id = plate.get(comp.slot)
        current_slot_comp = by_id.get(current_slot_id) if current_slot_id else None

        candidate_cost = _slot_monthly_cost(comp, monthly_requests)
        current_cost = (
            _slot_monthly_cost(current_slot_comp, monthly_requests)
            if current_slot_comp is not None
            else 0.0
        )
        delta_usd = round(candidate_cost - current_cost, 2)

        badges = _check_component_compliance(comp, requirements) + _check_component_scale(
            comp, peak_rps, requirements
        )

        # Low-overhead cards (<= 25ms) do not materially drive LLM-induced SLA overruns.
        if comp.latency_overhead_ms > 25.0:
            slot_overhead_before = (
                current_slot_comp.latency_overhead_ms if current_slot_comp is not None else 0.0
            )
            projected_p50 = base_llm_ms + (
                current_overhead - slot_overhead_before + comp.latency_overhead_ms
            )
            projected_p95 = projected_p50 * P95_LATENCY_MULTIPLIER
            worsens_or_causes_breach = (
                comp.latency_overhead_ms > slot_overhead_before
                or base_llm_ms * P95_LATENCY_MULTIPLIER <= requirements.max_latency_ms
            )

            if comp.latency_overhead_ms > 0.25 * requirements.max_latency_ms:
                badges.append(
                    CompatibilityBadge(
                        badge_type=BadgeType.LATENCY_RISK,
                        severity=BadgeSeverity.WARNING,
                        slot=comp.slot,
                        component_id=comp.id,
                        component_name=comp.name,
                        reason=(
                            f"Adds {comp.latency_overhead_ms:.0f}ms overhead "
                            f"(>25% of {requirements.max_latency_ms:.0f}ms SLA)."
                        ),
                    )
                )
            elif projected_p50 > requirements.max_latency_ms and worsens_or_causes_breach:
                badges.append(
                    CompatibilityBadge(
                        badge_type=BadgeType.LATENCY_RISK,
                        severity=BadgeSeverity.BLOCKER,
                        slot=comp.slot,
                        component_id=comp.id,
                        component_name=comp.name,
                        reason=(
                            f"Projected P50 {projected_p50:.0f}ms exceeds SLA "
                            f"{requirements.max_latency_ms:.0f}ms."
                        ),
                    )
                )
            elif projected_p95 > requirements.max_latency_ms and worsens_or_causes_breach:
                badges.append(
                    CompatibilityBadge(
                        badge_type=BadgeType.LATENCY_RISK,
                        severity=BadgeSeverity.WARNING,
                        slot=comp.slot,
                        component_id=comp.id,
                        component_name=comp.name,
                        reason=(
                            f"Projected P95 {projected_p95:.0f}ms exceeds SLA "
                            f"{requirements.max_latency_ms:.0f}ms."
                        ),
                    )
                )

        badge_types = list(dict.fromkeys(b.badge_type for b in badges))
        is_blocked = BadgeType.COMPLIANCE_BLOCK in badge_types
        cards.append(
            ComponentCardView(
                component=comp,
                is_selected=(current_slot_id == comp.id),
                is_blocked=is_blocked,
                slot_monthly_cost_usd=candidate_cost,
                cost_delta_usd=delta_usd,
                cost_delta_label=format_cost_delta(delta_usd),
                badges=badges,
                badge_types=badge_types,
            )
        )
    return cards


def filter_component_cards(
    cards: list[ComponentCardView],
    slot_filter: Optional[ProductionSlot] = None,
    hide_badges: Optional[set[BadgeType]] = None,
    compatible_only: bool = False,
) -> list[ComponentCardView]:
    """Filter component cards by slot and Compatibility Filter badges."""
    blocked_types = set(hide_badges or set())
    if compatible_only:
        blocked_types.update(
            {BadgeType.COMPLIANCE_BLOCK, BadgeType.LATENCY_RISK, BadgeType.SCALE_MISMATCH}
        )

    filtered: list[ComponentCardView] = []
    for card in cards:
        if slot_filter is not None and card.component.slot != slot_filter:
            continue
        if any(bt in blocked_types for bt in card.badge_types):
            continue
        filtered.append(card)
    return filtered


def evaluate_plate_state(
    plate: dict[ProductionSlot, Optional[str]],
    requirements: WorkloadRequirements,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> PlateEvaluation:
    """Evaluate completeness, badges, TCO, and the Prod Ready: Blocked/Ready gate."""
    components = catalog if catalog is not None else load_catalog()
    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()
    by_id = {comp.id: comp for comp in components}

    normalized_plate: dict[ProductionSlot, Optional[str]] = {
        slot: plate.get(slot) for slot in REQUIRED_SLOTS
    }
    missing_slots = [
        slot
        for slot, comp_id in normalized_plate.items()
        if not comp_id or comp_id not in by_id or by_id[comp_id].slot != slot
    ]
    populated_slots = len(REQUIRED_SLOTS) - len(missing_slots)

    if not missing_slots:
        overrides = {slot: str(comp_id) for slot, comp_id in normalized_plate.items()}
        stack_eval, calc_result = evaluate_stack(
            requirements,
            selected_overrides=overrides,
            catalog=components,
            pricing_catalog=models,
        )
        block_reasons = [
            f"[{b.badge_type.value}] {b.slot.value}: {b.reason}"
            for b in stack_eval.badges
            if b.severity == BadgeSeverity.BLOCKER
        ]
        if stack_eval.exceeds_budget and requirements.monthly_budget_usd is not None:
            block_reasons.append(
                f"Monthly TCO ${stack_eval.monthly_total_tco_usd:,.2f} exceeds "
                f"budget cap ${requirements.monthly_budget_usd:,.2f}."
            )
        if requirements.deployment_preference == DeploymentPreference.VPC:
            for slot, rec in stack_eval.slots.items():
                modes = rec.selected.deployment_modes
                if "vpc" not in modes and "on_prem" not in modes:
                    msg = (
                        f"VPC Violation in {slot.value}: {rec.selected.id} supports {modes}."
                    )
                    if msg not in block_reasons:
                        block_reasons.append(msg)

        prod_ready = stack_eval.is_production_ready and not block_reasons
        return PlateEvaluation(
            plate=normalized_plate,
            populated_slots=populated_slots,
            missing_slots=[],
            prod_ready=prod_ready,
            status_label="Prod Ready: Ready" if prod_ready else "Prod Ready: Blocked",
            block_reasons=block_reasons,
            badges=stack_eval.badges,
            monthly_infra_usd=stack_eval.monthly_infra_usd,
            monthly_llm_usd=stack_eval.monthly_llm_usd,
            monthly_total_tco_usd=stack_eval.monthly_total_tco_usd,
            total_overhead_ms=stack_eval.total_stack_overhead_ms,
            total_p50_latency_ms=calc_result.latency.total_p50_latency_ms,
            stack_evaluation=stack_eval,
            calculator_result=calc_result,
        )

    # Partial plate: compute deterministic partial metrics and block on missing slots.
    base_calc = calculate_workload(requirements, stack_overhead_ms=0.0, pricing_catalog=models)
    selected_comps = [
        by_id[comp_id]
        for slot, comp_id in normalized_plate.items()
        if slot not in missing_slots and comp_id is not None
    ]
    partial_overhead = round(sum(c.latency_overhead_ms for c in selected_comps), 2)
    partial_calc = calculate_workload(
        requirements, stack_overhead_ms=partial_overhead, pricing_catalog=models
    )
    partial_infra = round(
        sum(
            _slot_monthly_cost(c, partial_calc.traffic.monthly_requests)
            for c in selected_comps
        ),
        2,
    )
    partial_tco = round(
        partial_infra + partial_calc.cost.monthly_llm_usd + partial_calc.cost.eval_judge_monthly_usd,
        2,
    )

    partial_badges: list[CompatibilityBadge] = []
    for comp in selected_comps:
        partial_badges.extend(_check_component_compliance(comp, requirements))
        partial_badges.extend(
            _check_component_scale(comp, base_calc.traffic.peak_rps, requirements)
        )

    block_reasons = [f"Missing required slot: {slot.value}" for slot in missing_slots]
    block_reasons.extend(
        f"[{b.badge_type.value}] {b.slot.value}: {b.reason}"
        for b in partial_badges
        if b.severity == BadgeSeverity.BLOCKER
    )
    if (
        requirements.monthly_budget_usd is not None
        and partial_tco > requirements.monthly_budget_usd
    ):
        block_reasons.append(
            f"Partial TCO ${partial_tco:,.2f} exceeds budget cap "
            f"${requirements.monthly_budget_usd:,.2f}."
        )

    return PlateEvaluation(
        plate=normalized_plate,
        populated_slots=populated_slots,
        missing_slots=missing_slots,
        prod_ready=False,
        status_label="Prod Ready: Blocked",
        block_reasons=block_reasons,
        badges=partial_badges,
        monthly_infra_usd=partial_infra,
        monthly_llm_usd=partial_calc.cost.monthly_llm_usd,
        monthly_total_tco_usd=partial_tco,
        total_overhead_ms=partial_overhead,
        total_p50_latency_ms=partial_calc.latency.total_p50_latency_ms,
        stack_evaluation=None,
        calculator_result=partial_calc,
    )


def build_worker_trays(
    requirements: WorkloadRequirements,
    plate_eval: PlateEvaluation,
) -> list[dict[str, Any]]:
    """Build Supervisor + Worker tray definitions for multi-agent plate inspection."""
    trays: list[dict[str, Any]] = [
        {
            "tray_name": "Supervisor Tray",
            "model_id": requirements.topology.primary_model_id,
            "role": "Plan, delegate (ThreadPoolExecutor), verify gate, synthesize",
            "slots": [
                ProductionSlot.LLM_GATEWAY,
                ProductionSlot.ORCHESTRATION,
                ProductionSlot.GUARDRAILS,
                ProductionSlot.OBSERVABILITY,
                ProductionSlot.DEPLOYMENT,
            ],
        }
    ]
    worker_model = (
        requirements.topology.worker_model_id or requirements.topology.primary_model_id
    )
    for idx in range(1, requirements.topology.handoffs_per_request + 1):
        trays.append(
            {
                "tray_name": f"Worker {idx} Tray",
                "model_id": worker_model,
                "role": f"Scoped JSON handoff {idx} + mock MCP tool execution",
                "slots": [
                    ProductionSlot.LLM_GATEWAY,
                    ProductionSlot.MEMORY_RETRIEVAL,
                    ProductionSlot.GUARDRAILS,
                ],
            }
        )
    return trays


def critique_plate_via_openrouter(
    plate_eval: PlateEvaluation,
    requirements: WorkloadRequirements,
    client: OpenRouterClient,
    model: Optional[str] = None,
    max_tokens: int = MIN_CRITIQUE_MAX_TOKENS,
) -> PlateCritiqueOutput:
    """Call OpenRouter with >= 1500 max_tokens to critique the current Stack Builder plate."""
    payload = {
        "workload_name": requirements.workload_name,
        "topology": requirements.topology.model_dump(mode="json"),
        "deployment_preference": requirements.deployment_preference.value,
        "data_residency": requirements.data_residency,
        "compliance_requirements": requirements.compliance_requirements,
        "monthly_budget_usd": requirements.monthly_budget_usd,
        "max_latency_ms": requirements.max_latency_ms,
        "plate": {slot.value: cid for slot, cid in plate_eval.plate.items()},
        "prod_ready": plate_eval.prod_ready,
        "block_reasons": plate_eval.block_reasons,
        "monthly_infra_usd": plate_eval.monthly_infra_usd,
        "monthly_llm_usd": plate_eval.monthly_llm_usd,
        "monthly_total_tco_usd": plate_eval.monthly_total_tco_usd,
        "total_p50_latency_ms": plate_eval.total_p50_latency_ms,
    }
    import json

    return client.complete_structured(
        system_prompt=PLATE_CRITIQUE_SYSTEM_PROMPT,
        user_prompt=json.dumps(payload, indent=2),
        response_model=PlateCritiqueOutput,
        task_type="critique",
        max_tokens=max_tokens,
        model=model,
    )


def validate_and_update_session_state(
    session_state: Any,
    plate: dict[ProductionSlot, Optional[str]],
    requirements: WorkloadRequirements,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> PlateEvaluation:
    """Deterministically validate the plate and sync Pydantic state into st.session_state."""
    plate_eval = evaluate_plate_state(
        plate=plate,
        requirements=requirements,
        catalog=catalog,
        pricing_catalog=pricing_catalog,
    )
    session_state["requirements"] = requirements
    session_state["stack_plate"] = dict(plate_eval.plate)
    session_state["slot_overrides"] = {
        slot: comp_id
        for slot, comp_id in plate_eval.plate.items()
        if comp_id is not None
    }
    session_state["plate_validation"] = plate_eval
    return plate_eval


def _init_stack_builder_state(
    pricing_catalog: dict[str, ModelPricing],
    catalog: list[CatalogComponent],
) -> None:
    """Initialize shared Pydantic state keys if entering Stack Builder directly."""
    import streamlit as st

    if "requirements" not in st.session_state:
        st.session_state.requirements = build_default_requirements(pricing_catalog)
    if "slot_overrides" not in st.session_state:
        st.session_state.slot_overrides = {}
    if "stack_plate" not in st.session_state:
        overrides: dict[ProductionSlot, str] = st.session_state.slot_overrides
        if len(overrides) == len(REQUIRED_SLOTS):
            st.session_state.stack_plate = {
                slot: overrides[slot] for slot in REQUIRED_SLOTS
            }
        else:
            st.session_state.stack_plate = build_plate_for_preset(
                "option_a",
                st.session_state.requirements,
                catalog=catalog,
                pricing_catalog=pricing_catalog,
            )
    if "sb_last_preset" not in st.session_state:
        st.session_state.sb_last_preset = "Preset: Option A"


def _render_plate_slot_box(
    slot: ProductionSlot,
    plate_eval: PlateEvaluation,
    by_id: dict[str, CatalogComponent],
    plate: dict[ProductionSlot, Optional[str]],
    key_prefix: str = "plate",
) -> None:
    """Render one slot divider card inside the right-side plate or worker tray."""
    import streamlit as st

    comp_id = plate_eval.plate.get(slot)
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        if comp_id and comp_id in by_id:
            comp = by_id[comp_id]
            slot_cost = _slot_monthly_cost(
                comp,
                plate_eval.calculator_result.traffic.monthly_requests
                if plate_eval.calculator_result
                else 0,
            )
            c1.markdown(f"**{slot.value}**: {comp.name}")
            c1.caption(f"${slot_cost:,.2f}/mo | +{comp.latency_overhead_ms:.0f} ms | max {comp.max_rps:.0f} RPS")
            if c2.button("Clear", key=f"{key_prefix}_clear_{slot.value}", use_container_width=True):
                plate[slot] = None
                st.session_state.stack_plate = plate
                st.rerun()
        else:
            c1.markdown(f"**{slot.value}**: _Empty Slot_")
            c1.caption("Select a component card on the left to assign this slot.")


def _badge_pill(label: str, variant: Literal["selected", "ready", "warn", "block"]) -> str:
    """Return color-coded HTML pill badge matching the global app.py theme CSS."""
    return f'<span class="arch-badge arch-badge--{variant}">{label}</span>'


def render_stack_builder() -> None:
    """Render the compact Stack Builder screen sharing st.session_state with Workbench."""
    import streamlit as st

    pricing_catalog = load_pricing_catalog()
    catalog = load_catalog()
    by_id = {comp.id: comp for comp in catalog}
    _init_stack_builder_state(pricing_catalog, catalog)

    requirements: WorkloadRequirements = st.session_state.requirements
    plate: dict[ProductionSlot, Optional[str]] = dict(st.session_state.stack_plate)
    api_key = st.session_state.get("openrouter_api_key", os.getenv("OPENROUTER_API_KEY", ""))

    # Single sleek toolbar row: Preset + Topology + Slot Filter + Compatible Only
    with st.container(border=True):
        tb1, tb2, tb3, tb4 = st.columns([1.35, 1.45, 1.0, 0.85], gap="small")
        with tb1:
            preset_label = st.radio(
                "Preset",
                options=["Preset: Option A", "Start Empty"],
                horizontal=True,
                key="sb_preset_radio",
            )
            if preset_label != st.session_state.sb_last_preset:
                st.session_state.sb_last_preset = preset_label
                preset_key: Literal["option_a", "empty"] = (
                    "option_a" if preset_label == "Preset: Option A" else "empty"
                )
                plate = build_plate_for_preset(
                    preset_key,
                    requirements,
                    catalog=catalog,
                    pricing_catalog=pricing_catalog,
                )
                st.session_state.stack_plate = plate
                st.rerun()

        with tb2:
            topo_options = ["Single Agent", "Supervisor + Workers"]
            current_topo_idx = (
                0 if requirements.topology.pattern == ArchitecturePattern.SINGLE_AGENT else 1
            )
            topo_label = st.radio(
                "Topology",
                options=topo_options,
                index=current_topo_idx,
                horizontal=True,
                key="sb_topology_radio",
            )
            target_pattern = (
                ArchitecturePattern.SINGLE_AGENT
                if topo_label == "Single Agent"
                else ArchitecturePattern.SUPERVISOR_WORKERS
            )
            if target_pattern != requirements.topology.pattern:
                requirements = apply_topology_switch(
                    requirements, target_pattern, pricing_catalog=pricing_catalog
                )
                st.session_state.requirements = requirements
                st.rerun()

        with tb3:
            slot_options = ["All Slots"] + [s.value for s in REQUIRED_SLOTS]
            slot_choice = st.selectbox("Slot", options=slot_options, key="sb_slot_filter")
            slot_filter = None if slot_choice == "All Slots" else ProductionSlot(slot_choice)

        with tb4:
            st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
            compatible_only = st.checkbox("Compatible Only", value=False, key="sb_compat_only")

    cards = build_component_cards(
        requirements,
        plate,
        catalog=catalog,
        pricing_catalog=pricing_catalog,
    )
    filtered_cards = filter_component_cards(
        cards,
        slot_filter=slot_filter,
        compatible_only=compatible_only,
    )
    plate_eval = evaluate_plate_state(
        plate,
        requirements,
        catalog=catalog,
        pricing_catalog=pricing_catalog,
    )

    col_grid, col_plate = st.columns([2.0, 1.35], gap="medium")

    # Left/Center: 3-column component card grid immediately above the fold
    with col_grid:
        st.caption(f"Component Catalog — {len(filtered_cards)} shown for {requirements.workload_name}")
        if not filtered_cards:
            st.info("No components match the active Compatibility Filter.")
        else:
            grid_cols = st.columns(3)
            for idx, card in enumerate(filtered_cards):
                comp = card.component
                with grid_cols[idx % 3]:
                    with st.container(border=True):
                        pills: list[str] = []
                        if card.is_selected:
                            pills.append(_badge_pill("Added", "selected"))
                        for badge in card.badges:
                            variant: Literal["warn", "block"] = (
                                "block"
                                if badge.severity == BadgeSeverity.BLOCKER
                                else "warn"
                            )
                            pills.append(_badge_pill(badge.badge_type.value, variant))

                        st.markdown(f"**{comp.name}**")
                        if pills:
                            st.markdown("".join(pills), unsafe_allow_html=True)
                        st.caption(f"`{comp.slot.value}` | **{card.cost_delta_label}**")
                        st.caption(
                            f"${card.slot_monthly_cost_usd:,.0f}/mo | "
                            f"+{comp.latency_overhead_ms:.0f}ms | {comp.max_rps:.0f} RPS"
                        )
                        for badge in card.badges:
                            st.caption(badge.reason)

                        if card.is_selected:
                            btn_label = "Added"
                            btn_disabled = True
                        elif card.is_blocked:
                            btn_label = "Blocked"
                            btn_disabled = True
                        else:
                            btn_label = "Add to Plate"
                            btn_disabled = False

                        if st.button(
                            btn_label,
                            key=f"sb_add_{comp.id}",
                            disabled=btn_disabled,
                            use_container_width=True,
                        ):
                            plate[comp.slot] = comp.id
                            st.session_state.stack_plate = plate
                            st.rerun()

    # Right: Divided Plate (or Tabbed Worker Trays) + Prod Ready gate + Action buttons
    with col_plate:
        st.markdown("**Your Architecture Plate**")
        warning_badges = [
            b for b in plate_eval.badges if b.severity == BadgeSeverity.WARNING
        ]
        if not plate_eval.prod_ready:
            st.error(f"{plate_eval.status_label} ({plate_eval.populated_slots}/6 slots)")
            for reason in plate_eval.block_reasons:
                st.caption(f"- {reason}")
        elif warning_badges:
            st.warning(
                f"Prod Ready (with Warnings) ({plate_eval.populated_slots}/6 slots)"
            )
            seen_reasons: set[str] = set()
            for b in warning_badges:
                msg = f"{b.badge_type.value}: {b.reason}"
                if msg not in seen_reasons:
                    seen_reasons.add(msg)
                    st.caption(f"- {msg}")
        else:
            st.success(f"{plate_eval.status_label} ({plate_eval.populated_slots}/6 slots)")

        m1, m2, m3 = st.columns(3)
        m1.metric("Total TCO", f"${plate_eval.monthly_total_tco_usd:,.0f}")
        m2.metric("Infra", f"${plate_eval.monthly_infra_usd:,.0f}")
        m3.metric("P50", f"{plate_eval.total_p50_latency_ms / 1000.0:.1f}s" if plate_eval.total_p50_latency_ms >= 1000 else f"{plate_eval.total_p50_latency_ms:,.0f}ms")

        if requirements.topology.pattern == ArchitecturePattern.SINGLE_AGENT:
            st.caption("Divided 6-Slot Plate (Single Agent)")
            for slot in REQUIRED_SLOTS:
                _render_plate_slot_box(slot, plate_eval, by_id, plate, key_prefix="single")
        else:
            trays = build_worker_trays(requirements, plate_eval)
            tray_tabs = st.tabs([t["tray_name"] for t in trays])
            for tab, tray in zip(tray_tabs, trays):
                with tab:
                    st.caption(f"Model: `{tray['model_id']}` — {tray['role']}")
                    for slot in tray["slots"]:
                        _render_plate_slot_box(
                            slot,
                            plate_eval,
                            by_id,
                            plate,
                            key_prefix=tray["tray_name"].replace(" ", "_").lower(),
                        )

        b_critique, b_validate = st.columns(2)
        if b_critique.button("Critique My Plate", use_container_width=True):
            if not api_key.strip():
                st.warning("Add OPENROUTER_API_KEY in the sidebar expander to run Critique My Plate.")
            else:
                client = OpenRouterClient(api_key=api_key)
                try:
                    with st.spinner("Critiquing plate via OpenRouter..."):
                        st.session_state.plate_critique = critique_plate_via_openrouter(
                            plate_eval, requirements, client=client
                        )
                except (OpenRouterConfigError, OpenRouterResponseError) as exc:
                    st.error(f"OpenRouter critique failed: {exc}")
                finally:
                    client.close()

        if b_validate.button("Validate & Update", type="primary", use_container_width=True):
            validated = validate_and_update_session_state(
                st.session_state,
                plate,
                requirements,
                catalog=catalog,
                pricing_catalog=pricing_catalog,
            )
            if validated.prod_ready:
                st.success("Plate validated and synced to shared Workbench state.")
            else:
                st.warning("Plate synced to shared state, but remains Blocked for production.")

        critique: Optional[PlateCritiqueOutput] = st.session_state.get("plate_critique")
        if critique is not None:
            with st.container(border=True):
                st.markdown(f"**OpenRouter Plate Critique ({critique.verdict.upper()})**")
                st.markdown(critique.summary)
                if critique.risks:
                    st.markdown("**Risks:** " + "; ".join(critique.risks))
                if critique.recommended_swaps:
                    st.markdown("**Recommended Swaps:** " + "; ".join(critique.recommended_swaps))
