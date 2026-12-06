"""Unit tests for Plain-English intent_parser.py and LLM-as-a-Judge eval cost math."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from agents.prototype_builder import build_blueprint_markdown
from core.calculator import calculate_eval_judge_cost, calculate_workload, load_pricing_catalog
from core.discovery_wizard import apply_wizard_answers, get_default_wizard_answers
from core.intent_parser import (
    DynamicDiscoveryPlan,
    generate_dynamic_discovery_plan,
    parse_plain_english_intent,
)
from core.openrouter_client import OpenRouterClient
from core.schemas import (
    ArchitecturePattern,
    EvalStrategyConfig,
    ProductionSlot,
    TokenProfile,
    TopologyConfig,
    TrafficProfile,
    WorkloadRequirements,
)
from core.stack_engine import evaluate_stack


def test_offline_intent_parser_detects_domain_cloud_compliance_hitl_and_volume() -> None:
    plan = parse_plain_english_intent(
        "Build a HIPAA clinical patient intake agent on AWS Bedrock with human approval for 50k requests"
    )
    assert plan.used_openrouter is False
    assert plan.prefilled_answers["domain"] == "hipaa_intake"
    assert plan.prefilled_answers["cloud_deployment"] == "aws_bedrock_agentcore"
    assert plan.prefilled_answers["security"] == "vpc_us"
    assert plan.prefilled_answers["hitl_policy"] == "hybrid_risk_gated"
    assert plan.prefilled_answers["volume"] == "enterprise_750k"
    assert "HIPAA" in plan.custom_compliance
    assert any("ehr" in c["Connector"].lower() for c in plan.custom_mcp_connectors)

    # Custom domain fallback extracts custom connectors & title cleanly
    custom_plan = parse_plain_english_intent(
        "Automate internal Facilities Badge Provisioning with Workday and Slack on Azure"
    )
    assert custom_plan.prefilled_answers["domain"] == "custom_workload"
    assert custom_plan.prefilled_answers["cloud_deployment"] == "azure_foundry"
    assert any("workday" in c["Connector"].lower() for c in custom_plan.custom_mcp_connectors)


def test_generate_dynamic_discovery_plan_openrouter_and_sanitization() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        llm_plan = DynamicDiscoveryPlan(
            workload_name="EU Refund Concierge",
            summary="Tailored EU refund concierge on GCP Vertex.",
            prefilled_answers={
                "domain": "ecommerce_refund",
                "cloud_deployment": "gcp_vertex",
                "security": "vpc_eu",
                "hitl_policy": "hybrid_risk_gated",
                "invalid_step": "bogus_opt",
                "eval_strategy": "nonexistent_tool",
            },
            recommended_overrides={"hitl_policy": "full_hitl"},
            tailored_notes={"hitl_policy": "Enforce HITL above $500 refunds."},
            custom_mcp_connectors=[
                {
                    "Connector": "mock_shopify_refunds",
                    "Transport": "VPC MCP",
                    "Auth": "Approval-gated",
                    "pii_scrubbed": True,
                }
            ],
            custom_compliance=["PCI-DSS", "GDPR"],
            detected_keywords=["refund", "eu", "gcp"],
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": llm_plan.model_dump_json()}}]},
        )

    client = OpenRouterClient(api_key="test-key", transport=httpx.MockTransport(handler))
    plan = generate_dynamic_discovery_plan(
        "Build a refund concierge in EU on GCP", client=client
    )
    client.close()

    assert plan.used_openrouter is True
    assert len(captured) == 1
    assert captured[0]["max_tokens"] >= 1500
    assert plan.prefilled_answers["domain"] == "ecommerce_refund"
    assert plan.prefilled_answers["cloud_deployment"] == "gcp_vertex"
    # Invalid keys/options returned by the LLM are stripped cleanly.
    assert "invalid_step" not in plan.prefilled_answers
    assert plan.prefilled_answers["eval_strategy"] == "langfuse_judge"
    assert plan.recommended_overrides["hitl_policy"] == "full_hitl"


def test_eval_judge_sampling_cost_math_and_tco_rollup() -> None:
    models = load_pricing_catalog()
    haiku = models["anthropic/claude-haiku-4.5"]

    disabled = EvalStrategyConfig(enable_llm_judge=False)
    assert calculate_eval_judge_cost(disabled, 360_000, haiku, 2500, 300) == 0.0

    enabled_5pct = EvalStrategyConfig(
        provider_component_id="langfuse_llm_judge",
        enable_llm_judge=True,
        judge_model_id="anthropic/claude-haiku-4.5",
        online_sample_rate=0.05,
        golden_set_size=35,
        ci_runs_per_month=20,
        trajectory_eval_enabled=True,
    )
    # judge_in = 2500 + 300 + 600 = 3400; judge_out = 250
    # cost_per_eval = (3400/1e6)*0.8 + (250/1e6)*4.0 = 0.00272 + 0.001 = 0.00372
    # total_evals = 360_000*0.05 + 35*20 = 18_700
    # expected = round(18700 * 0.00372, 2) = 69.56
    cost_5pct = calculate_eval_judge_cost(enabled_5pct, 360_000, haiku, 2500, 300)
    assert cost_5pct == pytest.approx(69.56, abs=0.01)

    enabled_10pct = enabled_5pct.model_copy(update={"online_sample_rate": 0.10})
    cost_10pct = calculate_eval_judge_cost(enabled_10pct, 360_000, haiku, 2500, 300)
    assert cost_10pct > cost_5pct

    req = WorkloadRequirements(
        traffic=TrafficProfile(daily_requests=12_000, working_days_per_month=30),
        tokens=TokenProfile(),
        topology=TopologyConfig(
            pattern=ArchitecturePattern.SINGLE_AGENT,
            primary_model_id="anthropic/claude-sonnet-4.6",
        ),
        eval_strategy=enabled_5pct,
    )
    ev, calc = evaluate_stack(req)
    assert calc.cost.eval_judge_monthly_usd > 0.0
    assert ev.eval_judge_monthly_usd == calc.cost.eval_judge_monthly_usd
    assert ev.monthly_total_tco_usd == pytest.approx(
        ev.monthly_infra_usd + ev.monthly_llm_usd + ev.eval_judge_monthly_usd,
        abs=0.02,
    )


def test_blueprint_markdown_includes_cloud_hitl_and_eval_judge() -> None:
    res = apply_wizard_answers(
        {
            **get_default_wizard_answers(),
            "cloud_deployment": "databricks_mosaic",
            "hitl_policy": "hybrid_risk_gated",
            "eval_strategy": "databricks_mlflow",
        }
    )
    md = build_blueprint_markdown(
        requirements=res.requirements,
        slot_overrides=res.slot_overrides,
    )
    assert "Databricks" in md
    assert "hybrid_risk_gated" in md
    assert "20 min" in md
    assert "LLM-as-a-Judge" in md
    assert "10%" in md
    assert ProductionSlot.DEPLOYMENT.value in md
