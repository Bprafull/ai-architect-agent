"""Deterministic RPS, Peak TPM, token accounting, cache savings, latency, and LLM cost math."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from core.schemas import (
    ArchitecturePattern,
    CalculatorResult,
    CostBreakdown,
    EvalStrategyConfig,
    LatencyBreakdown,
    ModelPricing,
    TokenBreakdown,
    TokenProfile,
    TopologyConfig,
    TrafficMetrics,
    TrafficProfile,
    WorkloadRequirements,
)

DEFAULT_PRICING_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "pricing_2026.json"
P95_LATENCY_MULTIPLIER = 1.35


def load_pricing_catalog(path: Optional[Path] = None) -> dict[str, ModelPricing]:
    """Load 2026 LLM pricing and latency specifications keyed by model_id."""
    target = path or DEFAULT_PRICING_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    models = [ModelPricing.model_validate(entry) for entry in raw.get("models", [])]
    return {model.model_id: model for model in models}


def _split_cached_tokens(
    cacheable_tokens: int,
    cache_hit_rate: float,
    supports_prompt_caching: bool,
) -> tuple[int, int]:
    """Split cacheable prefix tokens into (cached_tokens, uncached_prefix_tokens)."""
    if not supports_prompt_caching or cacheable_tokens <= 0 or cache_hit_rate <= 0.0:
        return 0, cacheable_tokens
    cached = round(cacheable_tokens * cache_hit_rate)
    return cached, cacheable_tokens - cached


def _role_cost_per_request(
    uncached_input: int,
    cached_input: int,
    output_tokens: int,
    model: ModelPricing,
    apply_cache_discount: bool,
) -> float:
    """Compute USD cost per request for a single model role."""
    if apply_cache_discount:
        input_cost = (uncached_input / 1_000_000.0) * model.input_per_1m_usd
        cached_cost = (cached_input / 1_000_000.0) * model.cached_input_per_1m_usd
    else:
        input_cost = ((uncached_input + cached_input) / 1_000_000.0) * model.input_per_1m_usd
        cached_cost = 0.0
    output_cost = (output_tokens / 1_000_000.0) * model.output_per_1m_usd
    return input_cost + cached_cost + output_cost


def _call_latency_ms(model: ModelPricing, output_tokens: int) -> float:
    """Compute single LLM invocation latency in milliseconds from TTFT and output TPS."""
    return model.ttft_ms + (output_tokens / model.tps) * 1000.0


def calculate_tokens(
    tokens: TokenProfile,
    topology: TopologyConfig,
    primary_model: ModelPricing,
    worker_model: Optional[ModelPricing] = None,
) -> TokenBreakdown:
    """Compute deterministic per-request token usage for Single Agent or Supervisor+Workers."""
    tool_tokens_total = tokens.tool_calls_per_request * tokens.avg_tool_result_tokens

    if topology.pattern == ArchitecturePattern.SINGLE_AGENT:
        turns = topology.turns_per_request
        cacheable_prefix = tokens.avg_system_prompt_tokens * turns
        primary_cached, uncached_prefix = _split_cached_tokens(
            cacheable_prefix, tokens.cache_hit_rate, primary_model.supports_prompt_caching
        )
        # Prior turn outputs accumulate into subsequent turn prompts across multi-turn loops.
        replay_output_tokens = tokens.avg_output_tokens * (turns * (turns - 1) // 2)
        dynamic_input = (
            (tokens.avg_user_input_tokens * turns) + tool_tokens_total + replay_output_tokens
        )
        primary_uncached = uncached_prefix + dynamic_input
        primary_output = tokens.avg_output_tokens * turns

        worker_uncached = 0
        worker_cached = 0
        worker_output = 0
    else:
        resolved_worker = worker_model or primary_model
        handoffs = topology.handoffs_per_request

        # Supervisor executes 2 turns: initial delegation plan + final synthesis across worker outputs.
        sup_cacheable = tokens.avg_system_prompt_tokens * 2
        primary_cached, sup_uncached_prefix = _split_cached_tokens(
            sup_cacheable, tokens.cache_hit_rate, primary_model.supports_prompt_caching
        )
        sup_dynamic_input = (tokens.avg_user_input_tokens * 2) + (
            handoffs * tokens.avg_output_tokens
        )
        primary_uncached = sup_uncached_prefix + sup_dynamic_input
        primary_output = topology.supervisor_overhead_tokens + tokens.avg_output_tokens

        # Workers execute `handoffs` tasks, sharing tool results across the worker fan-out.
        wrk_cacheable = tokens.avg_system_prompt_tokens * handoffs
        worker_cached, wrk_uncached_prefix = _split_cached_tokens(
            wrk_cacheable, tokens.cache_hit_rate, resolved_worker.supports_prompt_caching
        )
        wrk_dynamic_input = (
            handoffs * (tokens.avg_user_input_tokens + topology.supervisor_overhead_tokens)
            + tool_tokens_total
        )
        worker_uncached = wrk_uncached_prefix + wrk_dynamic_input
        worker_output = handoffs * tokens.avg_output_tokens

    uncached_total = primary_uncached + worker_uncached
    cached_total = primary_cached + worker_cached
    input_total = uncached_total + cached_total
    output_total = primary_output + worker_output

    return TokenBreakdown(
        uncached_input_tokens_per_req=uncached_total,
        cached_input_tokens_per_req=cached_total,
        total_input_tokens_per_req=input_total,
        output_tokens_per_req=output_total,
        total_tokens_per_req=input_total + output_total,
        primary_uncached_input_tokens=primary_uncached,
        primary_cached_input_tokens=primary_cached,
        primary_output_tokens=primary_output,
        worker_uncached_input_tokens=worker_uncached,
        worker_cached_input_tokens=worker_cached,
        worker_output_tokens=worker_output,
    )


def calculate_traffic(traffic: TrafficProfile, total_tokens_per_req: int) -> TrafficMetrics:
    """Compute average/peak RPS, average/peak TPM, and monthly request volume."""
    active_seconds = traffic.active_hours_per_day * 3600.0
    avg_rps = traffic.daily_requests / active_seconds
    peak_rps = avg_rps * traffic.peak_multiplier
    avg_tpm = avg_rps * 60.0 * total_tokens_per_req
    peak_tpm = peak_rps * 60.0 * total_tokens_per_req
    monthly_requests = traffic.daily_requests * traffic.working_days_per_month

    return TrafficMetrics(
        avg_rps=round(avg_rps, 6),
        peak_rps=round(peak_rps, 6),
        avg_tpm=round(avg_tpm, 2),
        peak_tpm=round(peak_tpm, 2),
        monthly_requests=monthly_requests,
    )


def calculate_eval_judge_cost(
    eval_strategy: EvalStrategyConfig,
    monthly_requests: int,
    judge_model: ModelPricing,
    avg_trace_input_tokens: int,
    avg_trace_output_tokens: int,
) -> float:
    """Compute monthly LLM-as-a-Judge spend across online sampling and offline CI golden runs."""
    if not eval_strategy.enable_llm_judge:
        return 0.0

    # Rubric + trajectory scoring prompt adds ~600 input tokens and ~250 JSON output tokens per eval.
    rubric_overhead = 600 if eval_strategy.trajectory_eval_enabled else 400
    judge_input_tokens = min(
        judge_model.context_window,
        avg_trace_input_tokens + avg_trace_output_tokens + rubric_overhead,
    )
    judge_output_tokens = 250
    cost_per_eval = (judge_input_tokens / 1_000_000.0) * judge_model.input_per_1m_usd + (
        judge_output_tokens / 1_000_000.0
    ) * judge_model.output_per_1m_usd

    online_evals = monthly_requests * eval_strategy.online_sample_rate
    offline_ci_evals = eval_strategy.golden_set_size * eval_strategy.ci_runs_per_month
    total_evals = online_evals + offline_ci_evals
    return round(total_evals * cost_per_eval, 2)


def calculate_cost(
    token_breakdown: TokenBreakdown,
    primary_model: ModelPricing,
    worker_model: Optional[ModelPricing],
    traffic: TrafficProfile,
    monthly_requests: int,
    eval_strategy: Optional[EvalStrategyConfig] = None,
    judge_model: Optional[ModelPricing] = None,
) -> CostBreakdown:
    """Compute per-request, daily, monthly LLM costs, cache savings, and eval judge spend."""
    resolved_worker = worker_model or primary_model

    primary_actual = _role_cost_per_request(
        token_breakdown.primary_uncached_input_tokens,
        token_breakdown.primary_cached_input_tokens,
        token_breakdown.primary_output_tokens,
        primary_model,
        apply_cache_discount=True,
    )
    worker_actual = _role_cost_per_request(
        token_breakdown.worker_uncached_input_tokens,
        token_breakdown.worker_cached_input_tokens,
        token_breakdown.worker_output_tokens,
        resolved_worker,
        apply_cache_discount=True,
    )
    cost_per_req = primary_actual + worker_actual

    primary_uncached = _role_cost_per_request(
        token_breakdown.primary_uncached_input_tokens,
        token_breakdown.primary_cached_input_tokens,
        token_breakdown.primary_output_tokens,
        primary_model,
        apply_cache_discount=False,
    )
    worker_uncached = _role_cost_per_request(
        token_breakdown.worker_uncached_input_tokens,
        token_breakdown.worker_cached_input_tokens,
        token_breakdown.worker_output_tokens,
        resolved_worker,
        apply_cache_discount=False,
    )
    uncached_cost_per_req = primary_uncached + worker_uncached

    daily_llm = cost_per_req * traffic.daily_requests
    monthly_llm = cost_per_req * monthly_requests
    uncached_monthly = uncached_cost_per_req * monthly_requests
    savings_usd = max(0.0, uncached_monthly - monthly_llm)
    savings_pct = (savings_usd / uncached_monthly * 100.0) if uncached_monthly > 0 else 0.0

    eval_judge_monthly = (
        calculate_eval_judge_cost(
            eval_strategy=eval_strategy,
            monthly_requests=monthly_requests,
            judge_model=judge_model or primary_model,
            avg_trace_input_tokens=token_breakdown.total_input_tokens_per_req,
            avg_trace_output_tokens=token_breakdown.output_tokens_per_req,
        )
        if eval_strategy is not None
        else 0.0
    )

    return CostBreakdown(
        cost_per_request_usd=round(cost_per_req, 6),
        daily_llm_usd=round(daily_llm, 2),
        monthly_llm_usd=round(monthly_llm, 2),
        uncached_monthly_llm_usd=round(uncached_monthly, 2),
        monthly_cache_savings_usd=round(savings_usd, 2),
        cache_savings_pct=round(savings_pct, 2),
        eval_judge_monthly_usd=eval_judge_monthly,
    )


def calculate_latency(
    tokens: TokenProfile,
    topology: TopologyConfig,
    primary_model: ModelPricing,
    worker_model: Optional[ModelPricing] = None,
    stack_overhead_ms: float = 0.0,
) -> LatencyBreakdown:
    """Compute LLM execution latency plus stack overhead for P50 and P95 estimates."""
    if topology.pattern == ArchitecturePattern.SINGLE_AGENT:
        llm_latency_ms = topology.turns_per_request * _call_latency_ms(
            primary_model, tokens.avg_output_tokens
        )
    else:
        resolved_worker = worker_model or primary_model
        plan_ms = _call_latency_ms(primary_model, topology.supervisor_overhead_tokens)
        worker_call_ms = _call_latency_ms(resolved_worker, tokens.avg_output_tokens)
        if topology.parallel_workers:
            batches = math.ceil(topology.handoffs_per_request / topology.num_workers)
            worker_phase_ms = batches * worker_call_ms
        else:
            worker_phase_ms = topology.handoffs_per_request * worker_call_ms
        synth_ms = _call_latency_ms(primary_model, tokens.avg_output_tokens)
        llm_latency_ms = plan_ms + worker_phase_ms + synth_ms

    total_p50 = llm_latency_ms + stack_overhead_ms
    estimated_p95 = total_p50 * P95_LATENCY_MULTIPLIER

    return LatencyBreakdown(
        llm_latency_ms=round(llm_latency_ms, 2),
        stack_overhead_ms=round(stack_overhead_ms, 2),
        total_p50_latency_ms=round(total_p50, 2),
        estimated_p95_latency_ms=round(estimated_p95, 2),
    )


def calculate_workload(
    requirements: WorkloadRequirements,
    stack_overhead_ms: float = 0.0,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> CalculatorResult:
    """Run all deterministic workload calculations for a WorkloadRequirements spec."""
    catalog = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()
    topology = requirements.topology

    if topology.primary_model_id not in catalog:
        raise ValueError(f"Unknown primary_model_id: {topology.primary_model_id}")
    primary_model = catalog[topology.primary_model_id]

    worker_model: Optional[ModelPricing] = None
    resolved_worker_id: Optional[str] = None
    if topology.pattern == ArchitecturePattern.SUPERVISOR_WORKERS:
        resolved_worker_id = topology.worker_model_id or topology.primary_model_id
        if resolved_worker_id not in catalog:
            raise ValueError(f"Unknown worker_model_id: {resolved_worker_id}")
        worker_model = catalog[resolved_worker_id]

    token_breakdown = calculate_tokens(
        requirements.tokens, topology, primary_model, worker_model
    )
    traffic_metrics = calculate_traffic(
        requirements.traffic, token_breakdown.total_tokens_per_req
    )
    judge_model = catalog.get(requirements.eval_strategy.judge_model_id, primary_model)
    cost_breakdown = calculate_cost(
        token_breakdown,
        primary_model,
        worker_model,
        requirements.traffic,
        traffic_metrics.monthly_requests,
        eval_strategy=requirements.eval_strategy,
        judge_model=judge_model,
    )
    latency_breakdown = calculate_latency(
        requirements.tokens,
        topology,
        primary_model,
        worker_model,
        stack_overhead_ms=stack_overhead_ms,
    )
    exceeds_budget = (
        requirements.monthly_budget_usd is not None
        and (cost_breakdown.monthly_llm_usd + cost_breakdown.eval_judge_monthly_usd)
        > requirements.monthly_budget_usd
    )

    return CalculatorResult(
        pattern=topology.pattern,
        primary_model_id=topology.primary_model_id,
        worker_model_id=resolved_worker_id,
        traffic=traffic_metrics,
        tokens=token_breakdown,
        cost=cost_breakdown,
        latency=latency_breakdown,
        exceeds_budget=exceeds_budget,
    )
