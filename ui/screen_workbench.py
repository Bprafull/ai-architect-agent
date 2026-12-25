"""Split-screen Guided Discovery wizard + Live 5-Layer Architecture Workbench."""

from __future__ import annotations

import html as html_lib
import os
from typing import Any, Optional

from agents.supervisor import run_supervisor
from agents.workers import run_finops_worker
from core.calculator import load_pricing_catalog
from core.discovery_wizard import (
    WIZARD_STEPS,
    apply_wizard_answers,
    get_default_wizard_answers,
    get_recommended_option,
    preview_option_metrics,
)
from core.intent_parser import DynamicDiscoveryPlan, generate_dynamic_discovery_plan
from core.openrouter_client import (
    MIN_CRITIQUE_MAX_TOKENS,
    OpenRouterClient,
    OpenRouterConfigError,
    OpenRouterResponseError,
)
from core.schemas import (
    ArchitecturePattern,
    BadgeSeverity,
    CalculatorResult,
    CatalogComponent,
    DeploymentPreference,
    ModelPricing,
    ProductionSlot,
    StackEvaluation,
    SupervisorRunResult,
    TokenProfile,
    TopologyConfig,
    TrafficProfile,
    WorkloadRequirements,
)
from core.stack_engine import REQUIRED_SLOTS, evaluate_stack, load_catalog

COMPLIANCE_OPTIONS = ["SOC2", "GDPR", "HIPAA", "PCI-DSS", "FEDRAMP", "ZDR"]
RESIDENCY_OPTIONS = ["US", "EU", "GLOBAL"]
DOMAIN_CATEGORIES = [
    "All",
    "CX & Revenue",
    "Regulated & Legal",
    "Ops & Finance",
    "Engineering & IT",
    "Custom",
]


def _short_model_name(model_id: Optional[str]) -> str:
    """Return compact model slug without provider prefix for tables and diagrams."""
    if not model_id:
        return "-"
    return model_id.split("/", 1)[-1]


def _short_component_name(name: str) -> str:
    """Trim parenthetical suffixes for compact diagram nodes."""
    return name.split(" (", 1)[0]


def _format_latency(ms: float) -> str:
    """Format milliseconds cleanly as seconds when >= 1000ms to prevent KPI clipping."""
    if ms >= 1000.0:
        return f"{ms / 1000.0:.1f}s"
    return f"{ms:,.0f} ms"


def get_enterprise_scenario_presets(
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> dict[str, dict[str, Any]]:
    """Return the 3 quick enterprise scenario presets."""
    catalog = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()

    def _pick(preferred: str) -> str:
        return preferred if preferred in catalog else next(iter(catalog))

    return {
        "support_copilot": {
            "label": "Support Copilot",
            "prompt": (
                "Multi-agent B2B support copilot in VPC with CRM/Zendesk lookup, "
                "prompt caching, and SOC2/GDPR compliance."
            ),
            "requirements": WorkloadRequirements(
                workload_name="Enterprise Support Copilot",
                traffic=TrafficProfile(
                    daily_requests=12_000,
                    peak_multiplier=3.0,
                    active_hours_per_day=12.0,
                    working_days_per_month=30,
                ),
                tokens=TokenProfile(
                    avg_system_prompt_tokens=1500,
                    avg_user_input_tokens=700,
                    avg_output_tokens=300,
                    tool_calls_per_request=2,
                    avg_tool_result_tokens=350,
                    cache_hit_rate=0.75,
                ),
                topology=TopologyConfig(
                    pattern=ArchitecturePattern.SUPERVISOR_WORKERS,
                    primary_model_id=_pick("anthropic/claude-sonnet-4.6"),
                    worker_model_id=_pick("anthropic/claude-haiku-4.5"),
                    num_workers=2,
                    handoffs_per_request=2,
                    parallel_workers=True,
                    turns_per_request=2,
                    supervisor_overhead_tokens=250,
                ),
                max_latency_ms=15_000.0,
                compliance_requirements=["SOC2", "GDPR"],
                deployment_preference=DeploymentPreference.VPC,
                data_residency="US",
                monthly_budget_usd=15_000.0,
            ),
        },
        "hipaa_intake": {
            "label": "HIPAA Intake Agent",
            "prompt": (
                "Low-latency HIPAA clinical intake single-agent with strict US VPC "
                "isolation, ZDR, and automated pre-LLM PII scrubbing."
            ),
            "requirements": WorkloadRequirements(
                workload_name="HIPAA Clinical Intake Agent",
                traffic=TrafficProfile(
                    daily_requests=8_000,
                    peak_multiplier=2.5,
                    active_hours_per_day=12.0,
                    working_days_per_month=30,
                ),
                tokens=TokenProfile(
                    avg_system_prompt_tokens=1800,
                    avg_user_input_tokens=900,
                    avg_output_tokens=250,
                    tool_calls_per_request=1,
                    avg_tool_result_tokens=300,
                    cache_hit_rate=0.80,
                ),
                topology=TopologyConfig(
                    pattern=ArchitecturePattern.SINGLE_AGENT,
                    primary_model_id=_pick("anthropic/claude-sonnet-4.6"),
                    turns_per_request=2,
                ),
                max_latency_ms=10_000.0,
                compliance_requirements=["HIPAA", "SOC2", "ZDR"],
                deployment_preference=DeploymentPreference.VPC,
                data_residency="US",
                monthly_budget_usd=12_000.0,
            ),
        },
        "quote_to_cash": {
            "label": "Quote-to-Cash ERP",
            "prompt": (
                "High-throughput EU Quote-to-Cash ERP supervisor+workers pipeline "
                "with PCI-DSS controls, parallel validation, and strict audit logging."
            ),
            "requirements": WorkloadRequirements(
                workload_name="Quote-to-Cash ERP Automation",
                traffic=TrafficProfile(
                    daily_requests=25_000,
                    peak_multiplier=3.5,
                    active_hours_per_day=10.0,
                    working_days_per_month=30,
                ),
                tokens=TokenProfile(
                    avg_system_prompt_tokens=1400,
                    avg_user_input_tokens=650,
                    avg_output_tokens=280,
                    tool_calls_per_request=3,
                    avg_tool_result_tokens=400,
                    cache_hit_rate=0.70,
                ),
                topology=TopologyConfig(
                    pattern=ArchitecturePattern.SUPERVISOR_WORKERS,
                    primary_model_id=_pick("openai/gpt-5.2"),
                    worker_model_id=_pick("openai/gpt-5-mini"),
                    num_workers=3,
                    handoffs_per_request=3,
                    parallel_workers=True,
                    supervisor_overhead_tokens=250,
                ),
                max_latency_ms=18_000.0,
                compliance_requirements=["SOC2", "PCI-DSS"],
                deployment_preference=DeploymentPreference.VPC,
                data_residency="EU",
                monthly_budget_usd=30_000.0,
            ),
        },
    }


def apply_enterprise_preset(
    preset_key: str,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> tuple[WorkloadRequirements, str]:
    """Return the WorkloadRequirements and prompt description for an enterprise preset."""
    presets = get_enterprise_scenario_presets(pricing_catalog)
    if preset_key not in presets:
        raise ValueError(f"Unknown enterprise preset: {preset_key}")
    entry = presets[preset_key]
    return entry["requirements"], entry["prompt"]


def build_default_requirements(
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> WorkloadRequirements:
    """Create initial balanced enterprise workload defaults for the workbench."""
    req, _ = apply_enterprise_preset("support_copilot", pricing_catalog)
    return req


def build_kpi_cards(
    calc_result: CalculatorResult,
    evaluation: StackEvaluation,
    requirements: WorkloadRequirements,
) -> list[dict[str, str]]:
    """Build the 4 compact deterministic KPI cards from calculator.py and stack_engine.py."""
    budget = requirements.monthly_budget_usd
    judge_cost = calc_result.cost.eval_judge_monthly_usd
    if budget is not None:
        base_delta = f"Cap ${budget:,.0f} ({'Over' if evaluation.exceeds_budget else 'OK'})"
    else:
        base_delta = (
            f"LLM ${evaluation.monthly_llm_usd:,.0f} + Infra ${evaluation.monthly_infra_usd:,.0f}"
        )
    tco_delta = f"{base_delta} (+${judge_cost:,.0f} judge)" if judge_cost > 0 else base_delta

    peak_tpm = calc_result.traffic.peak_tpm
    tpm_delta = (
        f"{peak_tpm / 1000.0:,.0f}k Peak TPM"
        if peak_tpm >= 1000.0
        else f"{peak_tpm:,.0f} Peak TPM"
    )

    p50 = calc_result.latency.total_p50_latency_ms
    p95 = calc_result.latency.estimated_p95_latency_ms
    sla = requirements.max_latency_ms

    return [
        {
            "label": "Peak Load (RPS)",
            "value": f"{calc_result.traffic.peak_rps:.2f} RPS",
            "delta": tpm_delta,
        },
        {
            "label": "Monthly Total TCO",
            "value": f"${evaluation.monthly_total_tco_usd:,.0f}",
            "delta": tco_delta,
        },
        {
            "label": "Prompt Cache Savings",
            "value": f"${calc_result.cost.monthly_cache_savings_usd:,.0f}/mo",
            "delta": f"{calc_result.cost.cache_savings_pct:.0f}% saved",
        },
        {
            "label": "End-to-End P50 Latency",
            "value": _format_latency(p50),
            "delta": f"P95 {_format_latency(p95)} / SLA {_format_latency(sla)}",
        },
    ]


def build_mermaid_diagram(
    requirements: WorkloadRequirements,
    evaluation: StackEvaluation,
) -> str:
    """Generate a deterministic top-down Mermaid architecture diagram across all 6 slots."""
    slots = evaluation.slots
    guard = _short_component_name(slots[ProductionSlot.GUARDRAILS].selected.name)
    gw = _short_component_name(slots[ProductionSlot.LLM_GATEWAY].selected.name)
    orch = _short_component_name(slots[ProductionSlot.ORCHESTRATION].selected.name)
    mem = _short_component_name(slots[ProductionSlot.MEMORY_RETRIEVAL].selected.name)
    obs = _short_component_name(slots[ProductionSlot.OBSERVABILITY].selected.name)
    dep = _short_component_name(slots[ProductionSlot.DEPLOYMENT].selected.name)
    primary_short = _short_model_name(requirements.topology.primary_model_id)

    lines = [
        "flowchart TD",
        '    USER(["Client Request"]) --> GUARD["Guardrails<br/>' + guard + '"]',
        '    GUARD --> ORCH["Orchestration<br/>' + orch + '"]',
        '    ORCH --> GW["LLM Gateway<br/>' + gw + '"]',
    ]

    if requirements.topology.pattern == ArchitecturePattern.SINGLE_AGENT:
        lines.extend(
            [
                f'    GW --> AGENT["Single Agent<br/>{primary_short}"]',
                f'    AGENT <--> MEM["Memory & MCP<br/>{mem}"]',
                f'    AGENT --> OBS["Observability<br/>{obs}"]',
            ]
        )
    else:
        worker_short = _short_model_name(
            requirements.topology.worker_model_id or requirements.topology.primary_model_id
        )
        mode_label = "Parallel" if requirements.topology.parallel_workers else "Seq"
        lines.append(f'    GW --> SUP["Supervisor<br/>{primary_short}"]')
        for idx in range(1, requirements.topology.handoffs_per_request + 1):
            lines.append(
                f'    SUP -->|"{mode_label} #{idx}"| W{idx}["Worker {idx}<br/>{worker_short}"]'
            )
            lines.append(f'    W{idx} <--> MEM["Memory & MCP<br/>{mem}"]')
            lines.append(f'    W{idx} --> SYNTH["Supervisor<br/>Synthesis"]')
        lines.append(f'    SYNTH --> OBS["Observability<br/>{obs}"]')

    lines.append(f'    OBS -.-> DEP["Deployment<br/>{dep}"]')
    return "\n".join(lines)


def build_five_layer_architecture_html(
    requirements: WorkloadRequirements,
    evaluation: StackEvaluation,
    calc_result: CalculatorResult,
    mcp_connectors: Optional[list[dict[str, Any]]] = None,
    approval_gates: Optional[list[str]] = None,
) -> str:
    """Render the custom 5-Layer Color-Coded HTML/CSS Architecture Diagram."""
    slots = evaluation.slots
    esc = html_lib.escape

    guard_rec = slots[ProductionSlot.GUARDRAILS]
    orch_rec = slots[ProductionSlot.ORCHESTRATION]
    gw_rec = slots[ProductionSlot.LLM_GATEWAY]
    mem_rec = slots[ProductionSlot.MEMORY_RETRIEVAL]
    obs_rec = slots[ProductionSlot.OBSERVABILITY]
    dep_rec = slots[ProductionSlot.DEPLOYMENT]

    topo = requirements.topology
    primary_short = _short_model_name(topo.primary_model_id)
    worker_short = _short_model_name(calc_result.worker_model_id or topo.primary_model_id)
    hitl = requirements.hitl_policy
    eval_cfg = requirements.eval_strategy

    # Layer 1: Experience & Edge (Blue)
    l1_latency = dep_rec.selected.latency_overhead_ms
    l1_pills = [
        f"Workload: {esc(requirements.workload_name)}",
        f"Cloud: {esc(requirements.cloud_provider)} — {esc(_short_component_name(dep_rec.selected.name))}",
        f"Load: {requirements.traffic.daily_requests:,}/day ({calc_result.traffic.peak_rps:.2f} peak RPS)",
        f"SLA: {_format_latency(requirements.max_latency_ms)}",
    ]

    # Layer 2: Security & Guardrails (Amber) — includes HITL policy & triggers
    l2_cost = guard_rec.monthly_slot_cost_usd
    l2_lat = guard_rec.selected.latency_overhead_ms
    compliance_txt = ", ".join(requirements.compliance_requirements) or "Baseline"
    l2_pills = [
        f"Guardrails: {esc(_short_component_name(guard_rec.selected.name))}",
        f"Boundary: {esc(requirements.deployment_preference.value.upper())} ({esc(requirements.data_residency)})",
        f"Compliance: {esc(compliance_txt)}",
        f"HITL: {esc(hitl.mode.value)} (${hitl.dollar_threshold_usd:,.0f} cap, {hitl.approval_timeout_minutes}m SLA)",
        f"Triggers: conf<{hitl.confidence_floor:.2f}"
        + (" + neg sentiment" if hitl.escalate_on_negative_sentiment else ""),
    ]

    # Layer 3: Agent Orchestration (Indigo)
    l3_cost = round(
        evaluation.monthly_llm_usd + orch_rec.monthly_slot_cost_usd + gw_rec.monthly_slot_cost_usd,
        2,
    )
    l3_lat = round(
        calc_result.latency.llm_latency_ms
        + orch_rec.selected.latency_overhead_ms
        + gw_rec.selected.latency_overhead_ms,
        1,
    )
    if topo.pattern == ArchitecturePattern.SINGLE_AGENT:
        topo_pill = f"Single Agent ({topo.turns_per_request} turns)"
        model_pills = [f"Primary LLM: {esc(primary_short)}"]
    else:
        mode = "Parallel" if topo.parallel_workers else "Sequential"
        topo_pill = f"Supervisor + {topo.handoffs_per_request} Workers ({mode})"
        model_pills = [
            f"Supervisor: {esc(primary_short)}",
            f"Worker: {esc(worker_short)}",
        ]
    l3_pills = [
        topo_pill,
        *model_pills,
        f"Runtime: {esc(_short_component_name(orch_rec.selected.name))}",
        f"Gateway: {esc(_short_component_name(gw_rec.selected.name))}",
    ]

    # Layer 4: Knowledge & MCP Tools (Teal)
    l4_cost = mem_rec.monthly_slot_cost_usd
    l4_lat = mem_rec.selected.latency_overhead_ms
    connector_names = [
        str(c.get("Connector", "mock_connector"))
        for c in (mcp_connectors or [])
    ] or ["mock_salesforce_crm", "mock_zendesk_tickets"]
    l4_pills = [
        f"Memory: {esc(_short_component_name(mem_rec.selected.name))}",
        f"Cache Saved: ${calc_result.cost.monthly_cache_savings_usd:,.0f}/mo ({calc_result.cost.cache_savings_pct:.0f}%)",
        *[f"MCP: {esc(name)}" for name in connector_names[:3]],
    ]

    # Layer 5: Evals, Ops & Infra (Slate-Purple) — includes LLM-as-a-Judge & sampling
    judge_cost = calc_result.cost.eval_judge_monthly_usd
    l5_cost = round(obs_rec.monthly_slot_cost_usd + dep_rec.monthly_slot_cost_usd + judge_cost, 2)
    l5_lat = obs_rec.selected.latency_overhead_ms
    l5_pills = [
        f"Evals: {esc(_short_component_name(obs_rec.selected.name))}",
        f"Judge: {int(eval_cfg.online_sample_rate * 100)}% sample (${judge_cost:,.0f}/mo) | {eval_cfg.golden_set_size} golden",
        f"Trajectory Eval: {'On' if eval_cfg.trajectory_eval_enabled else 'Off'}",
        f"Cloud Service: {esc(_short_component_name(dep_rec.selected.name))}",
    ]

    layers = [
        ("blue", "1. Experience &amp; Edge", f"+{l1_latency:.0f}ms edge", l1_pills),
        ("amber", "2. Security &amp; Guardrails", f"+{l2_lat:.0f}ms | ${l2_cost:,.0f}/mo", l2_pills),
        ("indigo", "3. Agent Orchestration", f"{_format_latency(l3_lat)} | ${l3_cost:,.0f}/mo", l3_pills),
        ("teal", "4. Knowledge &amp; MCP Tools", f"+{l4_lat:.0f}ms | ${l4_cost:,.0f}/mo", l4_pills),
        ("purple", "5. Evals, Ops &amp; Infra", f"+{l5_lat:.0f}ms | ${l5_cost:,.0f}/mo", l5_pills),
    ]

    blocks: list[str] = ['<div class="arch-stack-wrap">']
    for idx, (color_key, title, metrics_badge, pills) in enumerate(layers):
        pills_html = "".join(f'<span class="arch-pill">{pill}</span>' for pill in pills)
        blocks.append(
            f'<div class="arch-layer arch-layer--{color_key}">'
            f'<div class="arch-layer-head">'
            f'<span class="arch-layer-title">{title}</span>'
            f'<span class="arch-layer-metrics">{metrics_badge}</span>'
            f"</div>"
            f'<div class="arch-layer-pills">{pills_html}</div>'
            f"</div>"
        )
        if idx < len(layers) - 1:
            blocks.append('<div class="arch-flow-arrow">&darr;</div>')
    blocks.append("</div>")
    return "".join(blocks)


def build_option_comparison_rows(
    requirements: WorkloadRequirements,
    selected_overrides: Optional[dict[ProductionSlot, str]] = None,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> list[dict[str, Any]]:
    """Evaluate Option A (Lean), Option B (Current), and Option C (Enterprise Multi-Agent)."""
    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()
    components = catalog if catalog is not None else load_catalog()

    fast_model = (
        "google/gemini-2.5-flash"
        if "google/gemini-2.5-flash" in models
        else requirements.topology.primary_model_id
    )
    sup_model = (
        "anthropic/claude-sonnet-4.6"
        if "anthropic/claude-sonnet-4.6" in models
        else requirements.topology.primary_model_id
    )
    wrk_model = (
        "anthropic/claude-haiku-4.5"
        if "anthropic/claude-haiku-4.5" in models
        else fast_model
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
    option_c_req = requirements.model_copy(
        update={
            "topology": TopologyConfig(
                pattern=ArchitecturePattern.SUPERVISOR_WORKERS,
                primary_model_id=sup_model,
                worker_model_id=wrk_model,
                num_workers=3,
                handoffs_per_request=min(3, requirements.topology.handoffs_per_request),
                parallel_workers=True,
                supervisor_overhead_tokens=requirements.topology.supervisor_overhead_tokens,
            )
        }
    )

    scenarios = [
        ("Option A: Lean", option_a_req, None),
        ("Option B: Current", requirements, selected_overrides),
        ("Option C: Enterprise", option_c_req, None),
    ]

    rows: list[dict[str, Any]] = []
    for label, req, overrides in scenarios:
        ev, calc = evaluate_stack(
            req,
            selected_overrides=overrides,
            catalog=components,
            pricing_catalog=models,
        )
        badge_labels = sorted({b.badge_type.value for b in ev.badges})
        pattern_short = (
            "Single" if req.topology.pattern == ArchitecturePattern.SINGLE_AGENT else "Sup+Workers"
        )
        rows.append(
            {
                "Option": label,
                "Pattern": pattern_short,
                "Primary": _short_model_name(req.topology.primary_model_id),
                "Worker": _short_model_name(calc.worker_model_id),
                "Peak RPS": round(calc.traffic.peak_rps, 2),
                "TCO/mo": f"${ev.monthly_total_tco_usd:,.0f}",
                "LLM/mo": f"${ev.monthly_llm_usd:,.0f}",
                "Infra/mo": f"${ev.monthly_infra_usd:,.0f}",
                "Judge/mo": f"${ev.eval_judge_monthly_usd:,.0f}",
                "Saved/mo": f"${calc.cost.monthly_cache_savings_usd:,.0f}",
                "P50": _format_latency(calc.latency.total_p50_latency_ms),
                "Status": "Ready" if ev.is_production_ready else ", ".join(badge_labels),
                "Slots": {s.value: rec.selected.name for s, rec in ev.slots.items()},
            }
        )
    return rows


def build_mcp_memory_summary(
    requirements: WorkloadRequirements,
    evaluation: StackEvaluation,
    calc_result: CalculatorResult,
) -> dict[str, Any]:
    """Build structured view data for the MCP & Memory tab."""
    memory_rec = evaluation.slots[ProductionSlot.MEMORY_RETRIEVAL]
    return {
        "memory_component": memory_rec.selected.name,
        "memory_id": memory_rec.selected.id,
        "memory_cost_usd": memory_rec.monthly_slot_cost_usd,
        "memory_max_rps": memory_rec.selected.max_rps,
        "memory_latency_ms": memory_rec.selected.latency_overhead_ms,
        "cached_tokens_per_req": calc_result.tokens.cached_input_tokens_per_req,
        "uncached_tokens_per_req": calc_result.tokens.uncached_input_tokens_per_req,
        "tool_calls_per_req": requirements.tokens.tool_calls_per_request,
        "mcp_connectors": [
            {
                "Connector": "mock_crm_read_only",
                "Transport": "MCP stdio (sandbox)",
                "Auth": "Mock fixture",
                "pii_scrubbed": True,
            },
            {
                "Connector": "mock_kb_retriever",
                "Transport": memory_rec.selected.id,
                "Auth": "Scoped read-only",
                "pii_scrubbed": True,
            },
        ],
    }


def build_guardrails_evals_summary(
    requirements: WorkloadRequirements,
    evaluation: StackEvaluation,
    calc_result: CalculatorResult,
    supervisor_result: Optional[SupervisorRunResult] = None,
) -> dict[str, Any]:
    """Build structured view data for the Guardrails & Evals tab."""
    guard_rec = evaluation.slots[ProductionSlot.GUARDRAILS]
    obs_rec = evaluation.slots[ProductionSlot.OBSERVABILITY]
    return {
        "guardrails_component": guard_rec.selected.name,
        "guardrails_cost_usd": guard_rec.monthly_slot_cost_usd,
        "observability_component": obs_rec.selected.name,
        "observability_cost_usd": obs_rec.monthly_slot_cost_usd,
        "compliance_requirements": requirements.compliance_requirements,
        "deployment_preference": requirements.deployment_preference.value,
        "data_residency": requirements.data_residency,
        "pii_pipeline": [
            "1. Pre-LLM regex & Presidio NER scrubbing on user input and tool payloads",
            "2. Strict Pydantic v2 schema validation on all worker handoffs",
            "3. Deterministic Verification Gate before Supervisor synthesis",
        ],
        "slo_targets": [
            f"P50 <= {requirements.max_latency_ms:,.0f} ms (current: {calc_result.latency.total_p50_latency_ms:,.0f} ms)",
            f"Peak load <= {guard_rec.selected.max_rps:,.0f} RPS (current: {calc_result.traffic.peak_rps:.2f} RPS)",
            "Zero unredacted PII egress across mock enterprise connectors",
        ],
        "eval_plan": (
            supervisor_result.eval_plan.model_dump(mode="json")
            if supervisor_result is not None
            else None
        ),
    }


def handle_discovery_chat_turn(
    user_message: str,
    requirements: WorkloadRequirements,
    evaluation: StackEvaluation,
    calc_result: CalculatorResult,
    client: Optional[OpenRouterClient] = None,
) -> str:
    """Answer discovery chat using OpenRouter grounded in deterministic metrics."""
    active_badges = [f"{b.badge_type.value}: {b.reason}" for b in evaluation.badges]
    context_summary = (
        f"Workload: {requirements.workload_name}\n"
        f"Cloud: {requirements.cloud_provider} ({requirements.deployment_preference.value}, {requirements.data_residency})\n"
        f"Topology: {requirements.topology.pattern.value} "
        f"(primary={requirements.topology.primary_model_id}, "
        f"worker={calc_result.worker_model_id or 'none'})\n"
        f"Peak RPS: {calc_result.traffic.peak_rps:.2f}, Peak TPM: {calc_result.traffic.peak_tpm:,.0f}\n"
        f"Monthly Total TCO: ${evaluation.monthly_total_tco_usd:,.2f} "
        f"(LLM=${evaluation.monthly_llm_usd:,.2f}, Infra=${evaluation.monthly_infra_usd:,.2f}, "
        f"Judge=${evaluation.eval_judge_monthly_usd:,.2f})\n"
        f"Cache Savings: ${calc_result.cost.monthly_cache_savings_usd:,.2f}/mo "
        f"({calc_result.cost.cache_savings_pct:.1f}%)\n"
        f"P50 Latency: {calc_result.latency.total_p50_latency_ms:,.0f} ms "
        f"(SLA={requirements.max_latency_ms:,.0f} ms)\n"
        f"HITL Mode: {requirements.hitl_policy.mode.value} "
        f"(timeout={requirements.hitl_policy.approval_timeout_minutes}m)\n"
        f"Compliance: {requirements.compliance_requirements}\n"
        f"Active Badges: {active_badges or ['None (Production Ready)']}"
    )

    if client is None:
        return (
            "OpenRouter API key is not configured, so here is a deterministic summary based on "
            "your live workbench numbers:\n\n"
            f"- **TCO**: ${evaluation.monthly_total_tco_usd:,.2f}/mo "
            f"(${calc_result.cost.monthly_cache_savings_usd:,.2f}/mo saved via caching; "
            f"${evaluation.eval_judge_monthly_usd:,.2f}/mo eval judge)\n"
            f"- **Peak Load**: {calc_result.traffic.peak_rps:.2f} RPS / "
            f"{calc_result.traffic.peak_tpm:,.0f} TPM\n"
            f"- **Readiness**: {'Production Ready' if evaluation.is_production_ready else '; '.join(active_badges)}\n\n"
            "Add an `OPENROUTER_API_KEY` in the sidebar expander to enable live OpenRouter advice."
        )

    system_prompt = (
        "You are an AI Systems Architect assistant in a live discovery workbench. "
        "Use ONLY the authoritative deterministic metrics below; NEVER recalculate RPS, TPM, "
        "cache savings, latency sums, or TCO. Be concise and actionable.\n\n"
        f"{context_summary}"
    )
    return client.chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        task_type="critique",
        max_tokens=MIN_CRITIQUE_MAX_TOKENS,
        temperature=0.2,
    )


def _render_mermaid_html(mermaid_code: str) -> None:
    """Render a readable dark-themed Mermaid diagram using streamlit.components.v1.html."""
    import streamlit.components.v1 as components

    escaped = mermaid_code.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = f"""
    <style>
      body {{ margin: 0; background: #0B1120; }}
      .mermaid-wrap {{
        background: #0F172A;
        border: 1px solid #1E293B;
        padding: 18px;
        border-radius: 10px;
        overflow-x: auto;
      }}
      .mermaid svg {{
        width: 100%;
        max-width: 100%;
        height: auto;
        min-height: 380px;
      }}
    </style>
    <div class="mermaid-wrap">
      <pre class="mermaid">{escaped}</pre>
    </div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{
        startOnLoad: true,
        theme: 'base',
        flowchart: {{ htmlLabels: true, nodeSpacing: 36, rankSpacing: 46, curve: 'basis' }},
        themeVariables: {{
          darkMode: true,
          background: '#0F172A',
          primaryColor: '#1E293B',
          primaryBorderColor: '#6366F1',
          primaryTextColor: '#F8FAFC',
          secondaryColor: '#1E1B4B',
          tertiaryColor: '#0F172A',
          lineColor: '#94A3B8',
          edgeLabelBackground: '#0F172A',
          fontSize: '15px'
        }}
      }});
    </script>
    """
    components.html(html, height=440, scrolling=True)


def _clear_advanced_override_widget_keys(session_state: Any) -> None:
    """Reset cached sidebar widget keys when the wizard updates shared requirements."""
    for key in list(session_state.keys()):
        if isinstance(key, str) and key.startswith("adv_"):
            del session_state[key]


def _render_advanced_overrides_sidebar(
    pricing_catalog: dict[str, ModelPricing],
    catalog: list[CatalogComponent],
) -> tuple[WorkloadRequirements, dict[ProductionSlot, str]]:
    """Render a single collapsed Advanced Overrides expander inside the minimal sidebar."""
    import streamlit as st

    defaults: WorkloadRequirements = st.session_state.requirements
    model_ids = list(pricing_catalog.keys())

    with st.sidebar:
        with st.expander("Advanced Overrides", expanded=False):
            st.caption("Fine-tune any wizard parameter or slot manually.")
            workload_name = st.text_input(
                "Workload Name", value=defaults.workload_name, key="adv_workload_name"
            )
            pattern_options = [p.value for p in ArchitecturePattern]
            pattern_val = st.selectbox(
                "Topology Pattern",
                options=pattern_options,
                index=pattern_options.index(defaults.topology.pattern.value),
                key="adv_pattern",
            )
            pattern = ArchitecturePattern(pattern_val)
            primary_idx = (
                model_ids.index(defaults.topology.primary_model_id)
                if defaults.topology.primary_model_id in model_ids
                else 0
            )
            primary_model_id = st.selectbox(
                "Primary Model", model_ids, index=primary_idx, key="adv_primary_model"
            )

            worker_model_id = defaults.topology.worker_model_id
            num_workers = defaults.topology.num_workers
            handoffs_per_request = defaults.topology.handoffs_per_request
            parallel_workers = defaults.topology.parallel_workers
            turns_per_request = defaults.topology.turns_per_request

            if pattern == ArchitecturePattern.SUPERVISOR_WORKERS:
                wrk_default = defaults.topology.worker_model_id or primary_model_id
                wrk_idx = model_ids.index(wrk_default) if wrk_default in model_ids else 0
                worker_model_id = st.selectbox(
                    "Worker Model", model_ids, index=wrk_idx, key="adv_worker_model"
                )
                c1, c2 = st.columns(2)
                handoffs_per_request = int(
                    c1.number_input(
                        "Handoffs (<=4)",
                        min_value=1,
                        max_value=4,
                        value=handoffs_per_request,
                        key="adv_handoffs",
                    )
                )
                num_workers = int(
                    c2.number_input(
                        "Worker Pool",
                        min_value=1,
                        max_value=10,
                        value=num_workers,
                        key="adv_workers",
                    )
                )
                parallel_workers = st.checkbox(
                    "Parallel Workers", value=parallel_workers, key="adv_parallel"
                )
            else:
                turns_per_request = int(
                    st.number_input(
                        "Turns / Request",
                        min_value=1,
                        max_value=20,
                        value=turns_per_request,
                        key="adv_turns",
                    )
                )

            t1, t2 = st.columns(2)
            daily_requests = int(
                t1.number_input(
                    "Daily Req",
                    min_value=1,
                    value=defaults.traffic.daily_requests,
                    step=1000,
                    key="adv_daily_req",
                )
            )
            peak_multiplier = float(
                t2.number_input(
                    "Peak Mult",
                    min_value=1.0,
                    max_value=50.0,
                    value=defaults.traffic.peak_multiplier,
                    step=0.5,
                    key="adv_peak_mult",
                )
            )
            b1, b2 = st.columns(2)
            max_latency_ms = float(
                b1.number_input(
                    "SLA (ms)",
                    min_value=500.0,
                    value=defaults.max_latency_ms,
                    step=500.0,
                    key="adv_sla_ms",
                )
            )
            monthly_budget_usd = float(
                b2.number_input(
                    "Budget ($)",
                    min_value=100.0,
                    value=defaults.monthly_budget_usd or 15_000.0,
                    step=500.0,
                    key="adv_budget_usd",
                )
            )

            dep_options = [d.value for d in DeploymentPreference]
            dep_val = st.selectbox(
                "Isolation",
                options=dep_options,
                index=dep_options.index(defaults.deployment_preference.value),
                key="adv_isolation",
            )
            residency = st.selectbox(
                "Residency",
                options=RESIDENCY_OPTIONS,
                index=RESIDENCY_OPTIONS.index(defaults.data_residency)
                if defaults.data_residency in RESIDENCY_OPTIONS
                else 0,
                key="adv_residency",
            )
            compliance = st.multiselect(
                "Compliance",
                options=COMPLIANCE_OPTIONS,
                default=[c for c in defaults.compliance_requirements if c in COMPLIANCE_OPTIONS],
                key="adv_compliance",
            )

            saved_overrides: dict[ProductionSlot, str] = st.session_state.get("slot_overrides", {})
            overrides: dict[ProductionSlot, str] = {}
            by_slot: dict[ProductionSlot, list[CatalogComponent]] = {s: [] for s in REQUIRED_SLOTS}
            for comp in catalog:
                by_slot[comp.slot].append(comp)
            for slot in REQUIRED_SLOTS:
                options = ["Auto (Best Fit)"] + [c.id for c in by_slot[slot]]
                saved_id = saved_overrides.get(slot)
                default_idx = options.index(saved_id) if saved_id in options else 0
                choice = st.selectbox(
                    slot.value,
                    options=options,
                    index=default_idx,
                    key=f"adv_slot_{slot.value}",
                )
                if choice != "Auto (Best Fit)":
                    overrides[slot] = choice

    updated = WorkloadRequirements(
        workload_name=workload_name or "Enterprise AI Agent",
        traffic=TrafficProfile(
            daily_requests=daily_requests,
            peak_multiplier=peak_multiplier,
            active_hours_per_day=defaults.traffic.active_hours_per_day,
            working_days_per_month=defaults.traffic.working_days_per_month,
        ),
        tokens=defaults.tokens,
        topology=TopologyConfig(
            pattern=pattern,
            primary_model_id=primary_model_id,
            worker_model_id=worker_model_id,
            num_workers=num_workers,
            handoffs_per_request=handoffs_per_request,
            parallel_workers=parallel_workers,
            turns_per_request=turns_per_request,
            supervisor_overhead_tokens=defaults.topology.supervisor_overhead_tokens,
        ),
        max_latency_ms=max_latency_ms,
        compliance_requirements=compliance,
        deployment_preference=DeploymentPreference(dep_val),
        data_residency=residency,
        monthly_budget_usd=monthly_budget_usd,
        cloud_provider=defaults.cloud_provider,
        hitl_policy=defaults.hitl_policy,
        eval_strategy=defaults.eval_strategy,
    )
    st.session_state.requirements = updated
    return updated, overrides


def _execute_multi_agent_architect_with_status(
    requirements: WorkloadRequirements,
    overrides: dict[ProductionSlot, str],
    api_key: str,
    catalog: list[CatalogComponent],
    pricing_catalog: dict[str, ModelPricing],
) -> None:
    """Execute multi-agent review inside a live st.status stage trace."""
    import streamlit as st

    with st.status("Running Multi-Agent Architect...", expanded=True) as status:
        st.write("Step 1/4: FinOps (Deterministic Python sizing, RPS, TPM, Judge & TCO)")
        finops_preview = run_finops_worker(
            requirements=requirements,
            selected_overrides=overrides,
            catalog=catalog,
            pricing_catalog=pricing_catalog,
        )
        st.write(
            f"FinOps locked: ${finops_preview.stack_evaluation.monthly_total_tco_usd:,.0f}/mo TCO "
            f"| {finops_preview.calculator_result.traffic.peak_rps:.2f} Peak RPS"
        )

        if not api_key.strip():
            st.warning(
                "Step 2/4 skipped: Add OPENROUTER_API_KEY in the sidebar expander to run "
                "Parallel Specialist Workers, Verification Gate, and Blueprint Synthesis."
            )
            status.update(
                label="FinOps complete (OpenRouter key needed for synthesis)",
                state="complete",
            )
            return

        st.write("Step 2/4: Parallel Specialist Workers (Stack Designer, Security Auditor, Eval Planner)")
        client = OpenRouterClient(api_key=api_key)
        try:
            result = run_supervisor(
                requirements=requirements,
                client=client,
                selected_overrides=overrides,
                catalog=catalog,
                pricing_catalog=pricing_catalog,
            )
            st.session_state.supervisor_result = result
            st.write("Step 3/4: Verification Gate (Budget cap, VPC isolation & compliance)")
            if result.verification_gate.passed:
                st.write("Step 4/4: Blueprint Synthesis complete (max_tokens >= 4096)")
                status.update(label="Multi-Agent Architect synthesis complete", state="complete")
            else:
                st.error(
                    "Step 4/4 blocked by Verification Gate: "
                    + "; ".join(v.message for v in result.verification_gate.violations)
                )
                status.update(label="Verification Gate blocked blueprint synthesis", state="error")
        except (OpenRouterConfigError, OpenRouterResponseError) as exc:
            st.error(f"OpenRouter run failed: {exc}")
            status.update(label="Multi-Agent Architect failed", state="error")
        finally:
            client.close()


def _render_wizard_left_column(
    col_wizard: Any,
    pricing_catalog: dict[str, ModelPricing],
    catalog: list[CatalogComponent],
    api_key: str,
) -> None:
    """Render Left Column (~44%): Plain-English Intake + 12-step Guided Discovery wizard."""
    import streamlit as st

    answers: dict[str, str] = dict(st.session_state.wizard_answers)
    step_idx = int(st.session_state.get("wizard_step_idx", 0))
    step_idx = max(0, min(len(WIZARD_STEPS) - 1, step_idx))
    step = WIZARD_STEPS[step_idx]

    tailored_overrides = st.session_state.get("tailored_overrides")
    tailored_notes = st.session_state.get("tailored_notes")
    custom_name = st.session_state.get("custom_workload_name")
    custom_connectors = st.session_state.get("custom_mcp_connectors")
    custom_compliance = st.session_state.get("custom_compliance")

    recommendation = get_recommended_option(
        step_idx,
        answers,
        tailored_overrides=tailored_overrides,
        tailored_notes=tailored_notes,
    )
    selected_id = answers.get(step.key, step.options[0].id)

    with col_wizard:
        # Plain-English Intake -> Dynamic MCQs
        with st.container(border=True):
            in_col, gen_col = st.columns([2.35, 1.35], gap="small")
            goal_prompt = in_col.text_input(
                "Plain-English Goal",
                value=st.session_state.get("goal_prompt", ""),
                placeholder="Describe what you want to build in plain terms...",
                label_visibility="collapsed",
                key="wb_goal_prompt_input",
            )
            st.session_state.goal_prompt = goal_prompt
            if gen_col.button(
                "Generate Tailored Questions",
                key="wb_generate_tailored_btn",
                use_container_width=True,
            ):
                if goal_prompt.strip():
                    plan: DynamicDiscoveryPlan = generate_dynamic_discovery_plan(
                        goal_prompt, api_key=api_key
                    )
                    st.session_state.wizard_answers = dict(plan.prefilled_answers)
                    st.session_state.tailored_overrides = dict(plan.recommended_overrides)
                    st.session_state.tailored_notes = dict(plan.tailored_notes)
                    st.session_state.custom_workload_name = plan.workload_name
                    st.session_state.custom_mcp_connectors = plan.custom_mcp_connectors
                    st.session_state.custom_compliance = plan.custom_compliance
                    st.session_state.dynamic_plan = plan
                    compiled = apply_wizard_answers(
                        plan.prefilled_answers,
                        pricing_catalog=pricing_catalog,
                        catalog=catalog,
                        custom_workload_name=plan.workload_name,
                        custom_mcp_connectors=plan.custom_mcp_connectors,
                        custom_compliance=plan.custom_compliance,
                    )
                    st.session_state.requirements = compiled.requirements
                    st.session_state.slot_overrides = compiled.slot_overrides
                    st.session_state.mcp_connectors = compiled.mcp_connectors
                    st.session_state.wizard_result = compiled
                    st.session_state.pop("stack_plate", None)
                    st.session_state.pop("supervisor_result", None)
                    _clear_advanced_override_widget_keys(st.session_state)
                    st.rerun()

            active_plan: Optional[DynamicDiscoveryPlan] = st.session_state.get("dynamic_plan")
            if active_plan is not None:
                mode_tag = "OpenRouter AI" if active_plan.used_openrouter else "Offline Parser"
                st.caption(f"{mode_tag}: {active_plan.summary}")

        # Guided Discovery Wizard Card
        with st.container(border=True):
            st.markdown(f"### Guided Discovery — Step {step_idx + 1} of {len(WIZARD_STEPS)}")
            st.progress((step_idx + 1) / len(WIZARD_STEPS))

            # Readable 6x2 step grid (two rows of 6 buttons)
            for row_start in (0, 6):
                row_cols = st.columns(6, gap="small")
                for offset, p_col in enumerate(row_cols):
                    idx = row_start + offset
                    if idx >= len(WIZARD_STEPS):
                        continue
                    btn_type = "primary" if idx == step_idx else "secondary"
                    if p_col.button(
                        f"{idx + 1}",
                        key=f"wiz_pill_{idx}",
                        type=btn_type,
                        help=WIZARD_STEPS[idx].title,
                        use_container_width=True,
                    ):
                        st.session_state.wizard_step_idx = idx
                        st.rerun()

            st.markdown(f"**{step.question}**")
            st.caption(f"Focus: {step.title}")

            visible_options = list(step.options)
            if step.key == "domain":
                cat_choice = st.selectbox(
                    "Filter Use Cases",
                    options=DOMAIN_CATEGORIES,
                    index=0,
                    key="wiz_domain_category_filter",
                )
                if cat_choice != "All":
                    visible_options = [o for o in visible_options if o.category == cat_choice]

            # Compact 2-column card grid for Step 1's 10+ use cases; clean stacked cards for other steps
            if step.key == "domain" and len(visible_options) > 4:
                grid_cols = st.columns(2, gap="small")
                for idx, opt in enumerate(visible_options):
                    with grid_cols[idx % 2]:
                        _render_wizard_option_card(
                            opt=opt,
                            step=step,
                            answers=answers,
                            selected_id=selected_id,
                            recommended_id=recommendation.option_id,
                            pricing_catalog=pricing_catalog,
                            catalog=catalog,
                            custom_name=custom_name,
                            custom_connectors=custom_connectors,
                            custom_compliance=custom_compliance,
                            compact=True,
                        )
            else:
                for opt in visible_options:
                    _render_wizard_option_card(
                        opt=opt,
                        step=step,
                        answers=answers,
                        selected_id=selected_id,
                        recommended_id=recommendation.option_id,
                        pricing_catalog=pricing_catalog,
                        catalog=catalog,
                        custom_name=custom_name,
                        custom_connectors=custom_connectors,
                        custom_compliance=custom_compliance,
                        compact=False,
                    )

            st.markdown(
                f'<div class="arch-note-box"><strong>Architect Note:</strong> '
                f"{html_lib.escape(recommendation.architect_note)}</div>",
                unsafe_allow_html=True,
            )

            nav_c1, nav_c2, nav_c3 = st.columns([1.0, 1.15, 1.45], gap="small")
            if nav_c1.button(
                "Back",
                key="wiz_prev_btn",
                disabled=(step_idx == 0),
                use_container_width=True,
            ):
                st.session_state.wizard_step_idx = max(0, step_idx - 1)
                st.rerun()
            if nav_c2.button(
                "Next Question",
                key="wiz_next_btn",
                disabled=(step_idx >= len(WIZARD_STEPS) - 1),
                use_container_width=True,
            ):
                st.session_state.wizard_step_idx = min(len(WIZARD_STEPS) - 1, step_idx + 1)
                st.rerun()
            if nav_c3.button(
                "Jump to Stack Builder",
                key="wiz_jump_sb_btn",
                type="primary",
                use_container_width=True,
            ):
                st.session_state._pending_screen = "Stack Builder"
                st.rerun()


def _render_wizard_option_card(
    opt: Any,
    step: Any,
    answers: dict[str, str],
    selected_id: str,
    recommended_id: str,
    pricing_catalog: dict[str, ModelPricing],
    catalog: list[CatalogComponent],
    custom_name: Optional[str],
    custom_connectors: Optional[list[dict[str, Any]]],
    custom_compliance: Optional[list[str]],
    compact: bool = False,
) -> None:
    """Render one interactive wizard MCQ card with deterministic cost/latency preview."""
    import streamlit as st

    is_selected = opt.id == selected_id
    is_recommended = opt.id == recommended_id
    opt_eval, opt_calc = preview_option_metrics(
        step.key,
        opt.id,
        answers,
        pricing_catalog=pricing_catalog,
        catalog=catalog,
        custom_workload_name=custom_name,
        custom_mcp_connectors=custom_connectors,
        custom_compliance=custom_compliance,
    )

    badges_html: list[str] = []
    if is_selected:
        badges_html.append('<span class="arch-badge arch-badge--selected">Selected</span>')
    if is_recommended:
        badges_html.append('<span class="arch-badge arch-badge--ready">Recommended</span>')
    badges_html.append(f'<span class="arch-badge">{html_lib.escape(opt.badge_hint)}</span>')

    with st.container(border=True):
        if compact:
            st.markdown(f"**{html_lib.escape(opt.title)}**", unsafe_allow_html=True)
            st.markdown("".join(badges_html), unsafe_allow_html=True)
            st.caption(opt.subtitle)
            st.caption(
                f"Preview: **${opt_eval.monthly_total_tco_usd:,.0f}/mo** | "
                f"P95 **{_format_latency(opt_calc.latency.estimated_p95_latency_ms)}**"
            )
            btn_label = "Selected" if is_selected else "Choose"
            clicked = st.button(
                btn_label,
                key=f"wiz_opt_{step.key}_{opt.id}",
                disabled=is_selected,
                type="primary" if is_selected else "secondary",
                use_container_width=True,
            )
        else:
            c_info, c_act = st.columns([3.0, 1.15], gap="small")
            with c_info:
                st.markdown(
                    f"**{html_lib.escape(opt.title)}** &nbsp; {''.join(badges_html)}",
                    unsafe_allow_html=True,
                )
                st.caption(opt.subtitle)
                st.caption(
                    f"Preview: **${opt_eval.monthly_total_tco_usd:,.0f}/mo** | "
                    f"P95 **{_format_latency(opt_calc.latency.estimated_p95_latency_ms)}**"
                )
            with c_act:
                btn_label = "Selected" if is_selected else "Choose"
                clicked = st.button(
                    btn_label,
                    key=f"wiz_opt_{step.key}_{opt.id}",
                    disabled=is_selected,
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                )

        if clicked:
            answers[step.key] = opt.id
            st.session_state.wizard_answers = answers
            compiled = apply_wizard_answers(
                answers,
                pricing_catalog=pricing_catalog,
                catalog=catalog,
                custom_workload_name=custom_name,
                custom_mcp_connectors=custom_connectors,
                custom_compliance=custom_compliance,
            )
            st.session_state.requirements = compiled.requirements
            st.session_state.slot_overrides = compiled.slot_overrides
            st.session_state.mcp_connectors = compiled.mcp_connectors
            st.session_state.wizard_result = compiled
            st.session_state.pop("stack_plate", None)
            st.session_state.pop("supervisor_result", None)
            _clear_advanced_override_widget_keys(st.session_state)
            st.rerun()


def _render_architecture_right_column(
    col_arch: Any,
    requirements: WorkloadRequirements,
    evaluation: StackEvaluation,
    calc_result: CalculatorResult,
    overrides: dict[ProductionSlot, str],
    catalog: list[CatalogComponent],
    pricing_catalog: dict[str, ModelPricing],
    api_key: str,
) -> None:
    """Render Right Column (~56%): 1-row KPI header, 5-layer HTML diagram, and 4 compact tabs."""
    import streamlit as st

    kpis = build_kpi_cards(calc_result, evaluation, requirements)
    wizard_result = st.session_state.get("wizard_result")
    mcp_connectors = (
        wizard_result.mcp_connectors
        if wizard_result is not None
        else st.session_state.get("mcp_connectors")
    )
    approval_gates = wizard_result.approval_gates if wizard_result is not None else None

    with col_arch:
        # 1-row KPI Header: Monthly TCO, P95 Latency, Peak TPM, Prod Ready badge
        k1, k2, k3, k4 = st.columns(4, gap="small")
        with k1:
            with st.container(border=True):
                st.metric(
                    label=kpis[1]["label"],
                    value=kpis[1]["value"],
                    delta=kpis[1]["delta"],
                )
        with k2:
            with st.container(border=True):
                p95 = calc_result.latency.estimated_p95_latency_ms
                st.metric(
                    label="P95 Latency",
                    value=_format_latency(p95),
                    delta=f"SLA {_format_latency(requirements.max_latency_ms)}",
                )
        with k3:
            with st.container(border=True):
                st.metric(
                    label="Peak TPM",
                    value=f"{calc_result.traffic.peak_tpm / 1000.0:,.0f}k"
                    if calc_result.traffic.peak_tpm >= 1000
                    else f"{calc_result.traffic.peak_tpm:,.0f}",
                    delta=f"{calc_result.traffic.peak_rps:.2f} RPS",
                )
        with k4:
            with st.container(border=True):
                warning_badges = [
                    b for b in evaluation.badges if b.severity == BadgeSeverity.WARNING
                ]
                if not evaluation.is_production_ready:
                    badge_cls = "arch-badge--block"
                    badge_txt = "Blocked"
                    sub_txt = f"{sum(1 for b in evaluation.badges if b.severity == BadgeSeverity.BLOCKER)} blocker(s)"
                elif warning_badges:
                    badge_cls = "arch-badge--warn"
                    badge_txt = "Prod Ready (with Warnings)"
                    sub_txt = f"{len(warning_badges)} warning(s)"
                else:
                    badge_cls = "arch-badge--ready"
                    badge_txt = "Prod Ready"
                    sub_txt = "All 6 slots pass"
                st.markdown(
                    '<div class="arch-text-card-title">Gate Status</div>'
                    f'<span class="arch-badge {badge_cls}">{badge_txt}</span>',
                    unsafe_allow_html=True,
                )
                st.caption(sub_txt)

        if evaluation.badges:
            if evaluation.is_production_ready:
                st.warning("Prod Ready (with Warnings): Review active warnings in your stack.")
            for badge in evaluation.badges:
                if badge.severity == BadgeSeverity.BLOCKER:
                    st.error(f"**{badge.badge_type.value}** (`{badge.slot.value}`): {badge.reason}")
                else:
                    st.caption(f"- **{badge.badge_type.value}** (`{badge.slot.value}`): {badge.reason}")

        # 5-Layer Color-Coded HTML/CSS Architecture Diagram
        five_layer_html = build_five_layer_architecture_html(
            requirements=requirements,
            evaluation=evaluation,
            calc_result=calc_result,
            mcp_connectors=mcp_connectors,
            approval_gates=approval_gates,
        )
        st.markdown(five_layer_html, unsafe_allow_html=True)

        # 4 Compact Tabs below the 5-layer diagram
        tab_compare, tab_chat, tab_review, tab_mermaid = st.tabs(
            [
                "Option A/B/C Comparison",
                "Architect Chat",
                "Run Multi-Agent Review",
                "Mermaid Source",
            ]
        )

        with tab_compare:
            rows = build_option_comparison_rows(
                requirements,
                selected_overrides=overrides,
                catalog=catalog,
                pricing_catalog=pricing_catalog,
            )
            display_rows = [{k: v for k, v in row.items() if k != "Slots"} for row in rows]
            st.dataframe(display_rows, use_container_width=True, hide_index=True)

            slot_rows = [
                {
                    "Slot": slot.value,
                    "Component": rec.selected.name,
                    "$/mo": f"${rec.monthly_slot_cost_usd:,.0f}",
                    "Lat": f"{rec.selected.latency_overhead_ms:.0f}ms",
                    "Max RPS": f"{rec.selected.max_rps:,.0f}",
                    "Modes": ", ".join(rec.selected.deployment_modes),
                }
                for slot, rec in evaluation.slots.items()
            ]
            st.dataframe(slot_rows, use_container_width=True, hide_index=True)

        with tab_chat:
            chat_box = st.container(height=230, border=True)
            with chat_box:
                for msg in st.session_state.chat_history:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

            prompt = st.chat_input("Ask the Architect about sizing, compliance, or trade-offs...")
            if prompt:
                st.session_state.chat_history.append({"role": "user", "content": prompt})
                client = OpenRouterClient(api_key=api_key) if api_key.strip() else None
                try:
                    reply = handle_discovery_chat_turn(
                        user_message=prompt,
                        requirements=requirements,
                        evaluation=evaluation,
                        calc_result=calc_result,
                        client=client,
                    )
                except (OpenRouterConfigError, OpenRouterResponseError) as exc:
                    reply = f"OpenRouter request error: {exc}"
                finally:
                    if client is not None:
                        client.close()
                st.session_state.chat_history.append({"role": "assistant", "content": reply})
                st.rerun()

        with tab_review:
            r_col1, r_col2 = st.columns([2.2, 1.3], gap="small")
            r_col1.caption(
                "Runs deterministic FinOps, then 3 parallel one-shot OpenRouter critiques "
                "(ThreadPoolExecutor) + a deterministic Verification Gate. Critiques are advisory; "
                "the Security Auditor is an LLM rubric check, not a security or compliance certification."
            )
            run_clicked = r_col2.button(
                "Run Architect",
                type="primary",
                use_container_width=True,
                key="wb_run_architect_btn",
            )
            if run_clicked:
                _execute_multi_agent_architect_with_status(
                    requirements, overrides, api_key, catalog, pricing_catalog
                )

            supervisor_result: Optional[SupervisorRunResult] = st.session_state.get("supervisor_result")
            if supervisor_result is not None:
                gate = supervisor_result.verification_gate
                if gate.passed and supervisor_result.blueprint is not None:
                    with st.expander("Verified Supervisor Blueprint", expanded=True):
                        st.markdown(
                            f"**Executive Summary:** {supervisor_result.blueprint.executive_summary}"
                        )
                        st.markdown(f"**FinOps Summary:** {supervisor_result.blueprint.finops_summary}")
                        st.write("**Rollout Phases:**", supervisor_result.blueprint.rollout_phases)
                else:
                    st.error(
                        "Verification Gate blocked blueprint synthesis: "
                        + "; ".join(v.message for v in gate.violations)
                    )

        with tab_mermaid:
            mermaid_src = build_mermaid_diagram(requirements, evaluation)
            st.code(mermaid_src, language="mermaid")
            with st.expander("Interactive Mermaid Preview", expanded=False):
                _render_mermaid_html(mermaid_src)


def render_workbench() -> None:
    """Render Screen 1: Split-screen Guided Discovery + Live 5-Layer Architecture."""
    import streamlit as st

    pricing_catalog = load_pricing_catalog()
    catalog = load_catalog()

    if "wizard_answers" not in st.session_state:
        st.session_state.wizard_answers = get_default_wizard_answers()
    if "wizard_step_idx" not in st.session_state:
        st.session_state.wizard_step_idx = 0
    if "requirements" not in st.session_state:
        compiled = apply_wizard_answers(
            st.session_state.wizard_answers,
            pricing_catalog=pricing_catalog,
            catalog=catalog,
        )
        st.session_state.requirements = compiled.requirements
        st.session_state.slot_overrides = compiled.slot_overrides
        st.session_state.mcp_connectors = compiled.mcp_connectors
        st.session_state.wizard_result = compiled
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "Describe what you want to build or step through the 12 Guided Discovery "
                    "questions on the left to watch your 5-layer architecture, TCO, and gate update live."
                ),
            }
        ]

    requirements, overrides = _render_advanced_overrides_sidebar(pricing_catalog, catalog)
    api_key = st.session_state.get("openrouter_api_key", os.getenv("OPENROUTER_API_KEY", ""))

    st.session_state.slot_overrides = dict(overrides)
    if len(overrides) == len(REQUIRED_SLOTS):
        st.session_state.stack_plate = {slot: overrides[slot] for slot in REQUIRED_SLOTS}

    evaluation, calc_result = evaluate_stack(
        requirements,
        selected_overrides=overrides,
        catalog=catalog,
        pricing_catalog=pricing_catalog,
    )

    col_wizard, col_arch = st.columns([0.44, 0.56], gap="medium")
    _render_wizard_left_column(col_wizard, pricing_catalog, catalog, api_key)
    _render_architecture_right_column(
        col_arch,
        requirements,
        evaluation,
        calc_result,
        overrides,
        catalog,
        pricing_catalog,
        api_key,
    )
