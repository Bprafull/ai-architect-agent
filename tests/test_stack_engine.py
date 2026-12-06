"""Unit tests for the 6-slot stack engine and compatibility badges."""

from __future__ import annotations

import pytest

from core.schemas import (
    ArchitecturePattern,
    BadgeSeverity,
    BadgeType,
    DeploymentPreference,
    ProductionSlot,
    TokenProfile,
    TopologyConfig,
    TrafficProfile,
    WorkloadRequirements,
)
from core.stack_engine import REQUIRED_SLOTS, evaluate_stack, load_catalog


def _base_requirements(**overrides) -> WorkloadRequirements:
    defaults = dict(
        workload_name="Enterprise Support Copilot",
        traffic=TrafficProfile(
            daily_requests=15_000,
            peak_multiplier=3.0,
            active_hours_per_day=12.0,
            working_days_per_month=30,
        ),
        tokens=TokenProfile(
            avg_system_prompt_tokens=1200,
            avg_user_input_tokens=600,
            avg_output_tokens=250,
            tool_calls_per_request=1,
            avg_tool_result_tokens=300,
            cache_hit_rate=0.75,
        ),
        topology=TopologyConfig(
            pattern=ArchitecturePattern.SUPERVISOR_WORKERS,
            primary_model_id="anthropic/claude-sonnet-4.6",
            worker_model_id="anthropic/claude-haiku-4.5",
            num_workers=2,
            handoffs_per_request=2,
            parallel_workers=True,
            supervisor_overhead_tokens=200,
        ),
        max_latency_ms=15_000.0,
        compliance_requirements=["SOC2", "GDPR"],
        deployment_preference=DeploymentPreference.VPC,
        data_residency="US",
    )
    defaults.update(overrides)
    return WorkloadRequirements(**defaults)


def test_catalog_covers_all_six_production_slots() -> None:
    catalog = load_catalog()
    slots_present = {comp.slot for comp in catalog}
    assert slots_present == set(REQUIRED_SLOTS)
    assert len(REQUIRED_SLOTS) == 6


def test_auto_select_produces_clean_six_slot_stack_and_tco() -> None:
    req = _base_requirements()
    evaluation, calc = evaluate_stack(req)

    assert set(evaluation.slots.keys()) == set(REQUIRED_SLOTS)
    assert evaluation.is_production_ready is True
    assert evaluation.has_compliance_block is False
    assert evaluation.has_latency_risk is False
    assert evaluation.has_scale_mismatch is False
    assert evaluation.monthly_infra_usd > 0
    assert evaluation.monthly_total_tco_usd == pytest.approx(
        evaluation.monthly_infra_usd + calc.cost.monthly_llm_usd, abs=0.02
    )


def test_compliance_block_for_saas_component_and_hipaa_on_prem() -> None:
    req = _base_requirements(
        compliance_requirements=["HIPAA", "PCI-DSS"],
        deployment_preference=DeploymentPreference.ON_PREM,
        data_residency="EU",
        topology=TopologyConfig(
            pattern=ArchitecturePattern.SINGLE_AGENT,
            primary_model_id="deepseek/deepseek-v3.2",
            turns_per_request=1,
        ),
    )
    evaluation, _ = evaluate_stack(
        req,
        selected_overrides={
            ProductionSlot.LLM_GATEWAY: "direct_openrouter_saas",
            ProductionSlot.OBSERVABILITY: "helicone_cloud",
        },
    )
    assert evaluation.has_compliance_block is True
    assert evaluation.is_production_ready is False
    compliance_badges = [
        b for b in evaluation.badges if b.badge_type == BadgeType.COMPLIANCE_BLOCK
    ]
    assert len(compliance_badges) >= 3
    assert all(b.severity == BadgeSeverity.BLOCKER for b in compliance_badges)


def test_latency_risk_blocker_and_warning() -> None:
    # Tight 2000ms SLA with heavy NeMo Guardrails + multi-agent LLM calls -> P50 blocker.
    blocker_req = _base_requirements(max_latency_ms=2000.0)
    blocker_eval, blocker_calc = evaluate_stack(
        blocker_req,
        selected_overrides={ProductionSlot.GUARDRAILS: "nemo_guardrails_vpc"},
    )
    assert blocker_calc.latency.total_p50_latency_ms > 2000.0
    assert blocker_eval.has_latency_risk is True
    assert blocker_eval.is_production_ready is False
    assert any(
        b.badge_type == BadgeType.LATENCY_RISK and b.severity == BadgeSeverity.BLOCKER
        for b in blocker_eval.badges
    )

    # Single fast Haiku call: P50 ~1850ms, P95 ~2498ms -> SLA 2200ms gives P95 warning only.
    warning_req = _base_requirements(
        max_latency_ms=2200.0,
        topology=TopologyConfig(
            pattern=ArchitecturePattern.SINGLE_AGENT,
            primary_model_id="anthropic/claude-haiku-4.5",
            turns_per_request=1,
        ),
    )
    warning_eval, warning_calc = evaluate_stack(warning_req)
    assert warning_calc.latency.total_p50_latency_ms <= 2200.0
    assert warning_calc.latency.estimated_p95_latency_ms > 2200.0
    assert warning_eval.has_latency_risk is True
    assert any(
        b.badge_type == BadgeType.LATENCY_RISK and b.severity == BadgeSeverity.WARNING
        for b in warning_eval.badges
    )


def test_scale_mismatch_blocker_overprovision_and_multi_agent_warning() -> None:
    # 50 peak RPS against SQLite FTS (max_rps=15) in Supervisor+Workers mode.
    high_load_req = _base_requirements(
        traffic=TrafficProfile(
            daily_requests=720_000,  # 720k / 43200s = 16.67 avg RPS * 3 = 50 peak RPS
            peak_multiplier=3.0,
            active_hours_per_day=12.0,
        ),
        max_latency_ms=30_000.0,
    )
    eval_high, _ = evaluate_stack(
        high_load_req,
        selected_overrides={ProductionSlot.MEMORY_RETRIEVAL: "sqlite_fts_local"},
    )
    assert eval_high.has_scale_mismatch is True
    assert eval_high.is_production_ready is False
    assert any(
        b.badge_type == BadgeType.SCALE_MISMATCH
        and b.severity == BadgeSeverity.BLOCKER
        and b.slot == ProductionSlot.MEMORY_RETRIEVAL
        for b in eval_high.badges
    )

    # Low traffic (0.1 peak RPS) forced onto onprem_k8s_cluster (min_rps=2.0) -> warning.
    low_load_req = _base_requirements(
        traffic=TrafficProfile(
            daily_requests=1000,
            peak_multiplier=2.0,
            active_hours_per_day=12.0,
        ),
        deployment_preference=DeploymentPreference.ON_PREM,
        compliance_requirements=["SOC2"],
        topology=TopologyConfig(
            pattern=ArchitecturePattern.SINGLE_AGENT,
            primary_model_id="meta-llama/llama-4-maverick-selfhosted",
            turns_per_request=1,
        ),
    )
    eval_low, _ = evaluate_stack(
        low_load_req,
        selected_overrides={ProductionSlot.DEPLOYMENT: "onprem_k8s_cluster"},
    )
    assert eval_low.has_scale_mismatch is True
    assert any(
        b.badge_type == BadgeType.SCALE_MISMATCH
        and b.severity == BadgeSeverity.WARNING
        and b.slot == ProductionSlot.DEPLOYMENT
        for b in eval_low.badges
    )


def test_invalid_slot_override_raises_value_error() -> None:
    req = _base_requirements()
    with pytest.raises(ValueError, match="Invalid override"):
        evaluate_stack(
            req,
            selected_overrides={ProductionSlot.GUARDRAILS: "sqlite_fts_local"},
        )
