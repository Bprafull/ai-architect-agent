"""Unit tests for the 12-step Discovery Wizard (10+ use cases, Cloud, HITL, Evals) & 5-layer HTML."""

from __future__ import annotations

import pytest

from core.discovery_wizard import (
    WIZARD_STEPS,
    apply_wizard_answers,
    get_default_wizard_answers,
    get_recommended_option,
    preview_option_metrics,
)
from core.schemas import ArchitecturePattern, DeploymentPreference, HitlMode, ProductionSlot
from core.stack_engine import evaluate_stack
from ui.screen_workbench import build_five_layer_architecture_html


def test_wizard_has_twelve_steps_and_ten_enterprise_use_cases_plus_custom() -> None:
    assert len(WIZARD_STEPS) == 12
    seen_keys: set[str] = set()
    for expected_idx, step in enumerate(WIZARD_STEPS):
        assert step.step_idx == expected_idx
        assert step.key not in seen_keys
        seen_keys.add(step.key)
        assert len(step.options) >= 3
        option_ids = [opt.id for opt in step.options]
        assert len(option_ids) == len(set(option_ids))

    domain_step = WIZARD_STEPS[0]
    assert domain_step.key == "domain"
    assert len(domain_step.options) == 11
    assert {o.id for o in domain_step.options} == {
        "support_copilot",
        "hipaa_intake",
        "quote_to_cash",
        "devops_copilot",
        "legal_contract",
        "financial_research",
        "sales_sdr",
        "hr_it_desk",
        "ecommerce_refund",
        "supply_chain",
        "custom_workload",
    }


def test_adaptive_recommendations_across_cloud_security_hitl_evals_and_models() -> None:
    base = get_default_wizard_answers()

    # HIPAA -> AWS Bedrock AgentCore (Step 5), Private VPC (Step 6), Full HITL (Step 8)
    assert get_recommended_option(5, {**base, "domain": "hipaa_intake"}).option_id == "aws_bedrock_agentcore"
    hipaa_sec = get_recommended_option(6, {**base, "domain": "hipaa_intake"})
    assert hipaa_sec.option_id == "vpc_us"
    assert "HIPAA" in hipaa_sec.architect_note
    assert get_recommended_option(8, {**base, "domain": "hipaa_intake"}).option_id == "full_hitl"

    # <2.0s SLA -> Single Agent (Step 4) & Gemini Flash (Step 10)
    fast_topo = get_recommended_option(4, {**base, "latency_sla": "realtime_2s"})
    assert fast_topo.option_id == "single_agent"
    assert "Single Agent" in fast_topo.architect_note
    assert get_recommended_option(10, {**base, "latency_sla": "realtime_2s"}).option_id == "speed_flash"

    # Databricks Mosaic (Step 5) -> MLflow Agent Eval (Step 9)
    assert get_recommended_option(9, {**base, "cloud_deployment": "databricks_mosaic"}).option_id == "databricks_mlflow"

    # On-Premises -> Self-hosted Llama 4 Maverick (Step 10)
    assert get_recommended_option(10, {**base, "security": "on_prem_airgapped"}).option_id == "sovereign_llama"

    # High-scale volume -> Qdrant (Step 7) & $40k cap (Step 11)
    assert get_recommended_option(7, {**base, "volume": "high_scale_3m"}).option_id == "scale_qdrant"
    assert get_recommended_option(11, {**base, "volume": "high_scale_3m"}).option_id == "enterprise_40k"

    with pytest.raises(ValueError, match="between 0 and 11"):
        get_recommended_option(12, base)


def test_cloud_hitl_eval_compilation_and_matching_card_preview() -> None:
    answers = {
        **get_default_wizard_answers(),
        "domain": "ecommerce_refund",
        "cloud_deployment": "azure_foundry",
        "hitl_policy": "hybrid_risk_gated",
        "eval_strategy": "deepeval_geval",
    }
    compiled = apply_wizard_answers(answers)
    assert compiled.requirements.cloud_provider == "Azure"
    assert compiled.slot_overrides[ProductionSlot.DEPLOYMENT] == "azure_foundry_agent"
    assert compiled.slot_overrides[ProductionSlot.OBSERVABILITY] == "deepeval_geval_trajectory"
    assert compiled.requirements.hitl_policy.mode == HitlMode.HYBRID_RISK_GATED
    assert compiled.requirements.hitl_policy.dollar_threshold_usd == 500.0
    assert 15 <= compiled.requirements.hitl_policy.approval_timeout_minutes <= 30
    assert compiled.requirements.eval_strategy.enable_llm_judge is True
    assert compiled.requirements.eval_strategy.trajectory_eval_enabled is True

    # Preview TCO and live evaluate_stack TCO must match identically.
    live_eval, live_calc = evaluate_stack(
        compiled.requirements,
        selected_overrides=compiled.slot_overrides,
    )
    prev_eval, prev_calc = preview_option_metrics(
        "eval_strategy", "deepeval_geval", answers
    )
    assert prev_eval.monthly_total_tco_usd == pytest.approx(live_eval.monthly_total_tco_usd, abs=0.01)
    assert prev_calc.latency.estimated_p95_latency_ms == pytest.approx(
        live_calc.latency.estimated_p95_latency_ms, abs=0.01
    )


def test_five_layer_architecture_html_renders_cloud_hitl_and_eval_judge() -> None:
    sup_res = apply_wizard_answers(
        {
            **get_default_wizard_answers(),
            "cloud_deployment": "gcp_vertex",
            "hitl_policy": "hybrid_risk_gated",
            "eval_strategy": "arize_phoenix",
        }
    )
    sup_eval, sup_calc = evaluate_stack(
        sup_res.requirements, selected_overrides=sup_res.slot_overrides
    )
    sup_html = build_five_layer_architecture_html(
        sup_res.requirements,
        sup_eval,
        sup_calc,
        mcp_connectors=sup_res.mcp_connectors,
        approval_gates=sup_res.approval_gates,
    )

    for cls_name in (
        "arch-layer--blue",
        "arch-layer--amber",
        "arch-layer--indigo",
        "arch-layer--teal",
        "arch-layer--purple",
    ):
        assert cls_name in sup_html

    assert "1. Experience &amp; Edge" in sup_html
    assert "GCP Vertex AI Agent Engine" in sup_html
    assert "hybrid_risk_gated" in sup_html
    assert "20m SLA" in sup_html
    assert "Arize Phoenix + CI Gates" in sup_html
    assert "10% sample" in sup_html
    assert sup_html.count("arch-flow-arrow") == 4

    single_res = apply_wizard_answers(
        {**get_default_wizard_answers(), "topology": "single_agent"}
    )
    single_eval, single_calc = evaluate_stack(
        single_res.requirements, selected_overrides=single_res.slot_overrides
    )
    single_html = build_five_layer_architecture_html(
        single_res.requirements,
        single_eval,
        single_calc,
        mcp_connectors=single_res.mcp_connectors,
    )
    assert "Single Agent (2 turns)" in single_html
    assert single_res.requirements.deployment_preference == DeploymentPreference.VPC
    assert single_res.requirements.topology.pattern == ArchitecturePattern.SINGLE_AGENT
