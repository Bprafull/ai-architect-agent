"""Unit tests for deterministic RPS, Peak TPM, token math, cache savings, and latency."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.calculator import (
    calculate_cost,
    calculate_latency,
    calculate_tokens,
    calculate_traffic,
    calculate_workload,
    load_pricing_catalog,
)
from core.schemas import (
    ArchitecturePattern,
    ModelPricing,
    TokenProfile,
    TopologyConfig,
    TrafficProfile,
    WorkloadRequirements,
)


def _sample_models() -> dict[str, ModelPricing]:
    return {
        "sup-model": ModelPricing(
            model_id="sup-model",
            display_name="Supervisor Pro",
            provider="Test",
            tier="frontier",
            input_per_1m_usd=3.0,
            cached_input_per_1m_usd=0.3,
            output_per_1m_usd=15.0,
            supports_prompt_caching=True,
            context_window=200000,
            max_output_tokens=16384,
            ttft_ms=500.0,
            tps=80.0,
            deployment_modes=["saas", "vpc"],
            data_residency=["US", "EU", "GLOBAL"],
            compliance_tags=["SOC2", "GDPR", "HIPAA"],
            max_rpm=5000,
            max_tpm=2_000_000,
        ),
        "wrk-model": ModelPricing(
            model_id="wrk-model",
            display_name="Worker Fast",
            provider="Test",
            tier="fast",
            input_per_1m_usd=0.5,
            cached_input_per_1m_usd=0.05,
            output_per_1m_usd=2.0,
            supports_prompt_caching=True,
            context_window=200000,
            max_output_tokens=8192,
            ttft_ms=250.0,
            tps=150.0,
            deployment_modes=["saas", "vpc"],
            data_residency=["US", "EU", "GLOBAL"],
            compliance_tags=["SOC2", "GDPR", "HIPAA"],
            max_rpm=10000,
            max_tpm=5_000_000,
        ),
        "nocache-model": ModelPricing(
            model_id="nocache-model",
            display_name="No Cache",
            provider="Test",
            tier="balanced",
            input_per_1m_usd=2.0,
            cached_input_per_1m_usd=2.0,
            output_per_1m_usd=8.0,
            supports_prompt_caching=False,
            context_window=128000,
            max_output_tokens=8192,
            ttft_ms=300.0,
            tps=100.0,
            deployment_modes=["vpc", "on_prem"],
            data_residency=["US", "EU", "LOCAL"],
            compliance_tags=["SOC2", "HIPAA"],
            max_rpm=5000,
            max_tpm=2_000_000,
        ),
    }


def test_load_pricing_catalog_has_2026_models() -> None:
    catalog = load_pricing_catalog()
    assert len(catalog) >= 6
    assert "anthropic/claude-sonnet-4.6" in catalog
    assert "openai/gpt-5.2" in catalog
    assert "google/gemini-2.5-flash" in catalog


def test_calculate_traffic_rps_and_peak_tpm() -> None:
    traffic = TrafficProfile(
        daily_requests=10_000,
        peak_multiplier=3.0,
        active_hours_per_day=10.0,
        working_days_per_month=30,
    )
    metrics = calculate_traffic(traffic, total_tokens_per_req=2000)

    assert metrics.avg_rps == pytest.approx(10_000 / 36_000, rel=1e-5)
    assert metrics.peak_rps == pytest.approx((10_000 / 36_000) * 3.0, rel=1e-5)
    assert metrics.monthly_requests == 300_000
    assert metrics.avg_tpm == pytest.approx((10_000 / 36_000) * 60 * 2000, rel=1e-4)
    assert metrics.peak_tpm == pytest.approx((10_000 / 36_000) * 3.0 * 60 * 2000, rel=1e-4)


def test_single_agent_tokens_and_cache_savings() -> None:
    models = _sample_models()
    tokens = TokenProfile(
        avg_system_prompt_tokens=1000,
        avg_user_input_tokens=500,
        avg_output_tokens=300,
        tool_calls_per_request=1,
        avg_tool_result_tokens=400,
        cache_hit_rate=0.8,
    )
    topology = TopologyConfig(
        pattern=ArchitecturePattern.SINGLE_AGENT,
        primary_model_id="sup-model",
        turns_per_request=2,
    )
    traffic = TrafficProfile(
        daily_requests=10_000,
        peak_multiplier=3.0,
        active_hours_per_day=10.0,
        working_days_per_month=30,
    )

    tb = calculate_tokens(tokens, topology, models["sup-model"])
    assert tb.cached_input_tokens_per_req == 1600
    assert tb.uncached_input_tokens_per_req == 2100
    assert tb.total_input_tokens_per_req == 3700
    assert tb.output_tokens_per_req == 600
    assert tb.total_tokens_per_req == 4300
    assert tb.worker_output_tokens == 0

    cost = calculate_cost(tb, models["sup-model"], None, traffic, monthly_requests=300_000)
    assert cost.cost_per_request_usd == pytest.approx(0.01578, rel=1e-6)
    assert cost.monthly_llm_usd == pytest.approx(4734.0, rel=1e-6)
    assert cost.uncached_monthly_llm_usd == pytest.approx(6030.0, rel=1e-6)
    assert cost.monthly_cache_savings_usd == pytest.approx(1296.0, rel=1e-6)
    assert cost.cache_savings_pct == pytest.approx(21.49, rel=1e-3)


def test_supervisor_workers_tokens_and_heterogeneous_model_cost() -> None:
    models = _sample_models()
    tokens = TokenProfile(
        avg_system_prompt_tokens=1000,
        avg_user_input_tokens=500,
        avg_output_tokens=300,
        tool_calls_per_request=1,
        avg_tool_result_tokens=400,
        cache_hit_rate=0.8,
    )
    topology = TopologyConfig(
        pattern=ArchitecturePattern.SUPERVISOR_WORKERS,
        primary_model_id="sup-model",
        worker_model_id="wrk-model",
        num_workers=2,
        handoffs_per_request=2,
        parallel_workers=True,
        supervisor_overhead_tokens=200,
    )

    tb = calculate_tokens(tokens, topology, models["sup-model"], models["wrk-model"])
    assert tb.primary_cached_input_tokens == 1600
    assert tb.primary_uncached_input_tokens == 2000
    assert tb.primary_output_tokens == 500
    assert tb.worker_cached_input_tokens == 1600
    assert tb.worker_uncached_input_tokens == 2200
    assert tb.worker_output_tokens == 600
    assert tb.total_tokens_per_req == 8500

    traffic = TrafficProfile(daily_requests=1000, working_days_per_month=30)
    cost_hetero = calculate_cost(
        tb, models["sup-model"], models["wrk-model"], traffic, monthly_requests=30_000
    )
    cost_homo = calculate_cost(
        tb, models["sup-model"], models["sup-model"], traffic, monthly_requests=30_000
    )
    assert cost_hetero.monthly_llm_usd < cost_homo.monthly_llm_usd


def test_no_cache_savings_when_model_lacks_caching() -> None:
    models = _sample_models()
    tokens = TokenProfile(
        avg_system_prompt_tokens=1500,
        avg_user_input_tokens=500,
        avg_output_tokens=200,
        tool_calls_per_request=0,
        cache_hit_rate=0.9,
    )
    topology = TopologyConfig(
        pattern=ArchitecturePattern.SINGLE_AGENT,
        primary_model_id="nocache-model",
        turns_per_request=1,
    )
    tb = calculate_tokens(tokens, topology, models["nocache-model"])
    assert tb.cached_input_tokens_per_req == 0
    assert tb.uncached_input_tokens_per_req == 2000

    cost = calculate_cost(
        tb,
        models["nocache-model"],
        None,
        TrafficProfile(daily_requests=1000),
        monthly_requests=30_000,
    )
    assert cost.monthly_cache_savings_usd == 0.0
    assert cost.cache_savings_pct == 0.0


def test_latency_parallel_vs_sequential_workers() -> None:
    models = _sample_models()
    tokens = TokenProfile(avg_output_tokens=300)
    base_topology = dict(
        pattern=ArchitecturePattern.SUPERVISOR_WORKERS,
        primary_model_id="sup-model",
        worker_model_id="wrk-model",
        num_workers=2,
        handoffs_per_request=2,
        supervisor_overhead_tokens=200,
    )
    parallel_lat = calculate_latency(
        tokens,
        TopologyConfig(**base_topology, parallel_workers=True),
        models["sup-model"],
        models["wrk-model"],
        stack_overhead_ms=120.0,
    )
    seq_lat = calculate_latency(
        tokens,
        TopologyConfig(**base_topology, parallel_workers=False),
        models["sup-model"],
        models["wrk-model"],
        stack_overhead_ms=120.0,
    )
    # plan = 500 + (200/80)*1000 = 3000; wrk = 250 + (300/150)*1000 = 2250; synth = 500 + (300/80)*1000 = 4250
    assert parallel_lat.llm_latency_ms == pytest.approx(9500.0)
    assert parallel_lat.total_p50_latency_ms == pytest.approx(9620.0)
    assert parallel_lat.estimated_p95_latency_ms == pytest.approx(9620.0 * 1.35)
    assert seq_lat.llm_latency_ms == pytest.approx(9500.0 + 2250.0)


def test_handoffs_bounded_to_four_by_schema() -> None:
    with pytest.raises(ValidationError):
        TopologyConfig(
            pattern=ArchitecturePattern.SUPERVISOR_WORKERS,
            primary_model_id="sup-model",
            handoffs_per_request=5,
        )


def test_calculate_workload_budget_and_unknown_model() -> None:
    models = _sample_models()
    req = WorkloadRequirements(
        traffic=TrafficProfile(daily_requests=10_000, working_days_per_month=30),
        tokens=TokenProfile(
            avg_system_prompt_tokens=1000,
            avg_user_input_tokens=500,
            avg_output_tokens=300,
            tool_calls_per_request=1,
            avg_tool_result_tokens=400,
            cache_hit_rate=0.8,
        ),
        topology=TopologyConfig(
            pattern=ArchitecturePattern.SINGLE_AGENT,
            primary_model_id="sup-model",
            turns_per_request=2,
        ),
        monthly_budget_usd=1000.0,
    )
    res = calculate_workload(req, pricing_catalog=models)
    assert res.exceeds_budget is True

    bad_req = req.model_copy(
        update={
            "topology": TopologyConfig(
                pattern=ArchitecturePattern.SINGLE_AGENT, primary_model_id="missing-model"
            )
        }
    )
    with pytest.raises(ValueError, match="Unknown primary_model_id"):
        calculate_workload(bad_req, pricing_catalog=models)
