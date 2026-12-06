"""Pydantic v2 domain models for workload inputs, deterministic math, and stack evaluation."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ArchitecturePattern(str, Enum):
    """Supported agent execution topologies."""

    SINGLE_AGENT = "single_agent"
    SUPERVISOR_WORKERS = "supervisor_workers"


class DeploymentPreference(str, Enum):
    """Target hosting isolation boundary."""

    SAAS = "saas"
    VPC = "vpc"
    ON_PREM = "on_prem"


class ProductionSlot(str, Enum):
    """The 6 required production architecture slots."""

    LLM_GATEWAY = "llm_gateway"
    ORCHESTRATION = "orchestration"
    MEMORY_RETRIEVAL = "memory_retrieval"
    GUARDRAILS = "guardrails"
    OBSERVABILITY = "observability"
    DEPLOYMENT = "deployment"


class BadgeType(str, Enum):
    """Compatibility badge categories surfaced by the stack engine."""

    COMPLIANCE_BLOCK = "Compliance Block"
    LATENCY_RISK = "Latency Risk"
    SCALE_MISMATCH = "Scale Mismatch"


class BadgeSeverity(str, Enum):
    """Severity level for compatibility badges."""

    BLOCKER = "blocker"
    WARNING = "warning"


class HitlMode(str, Enum):
    """Human-in-the-Loop governance modes."""

    FULL_HITL = "full_hitl"
    HYBRID_RISK_GATED = "hybrid_risk_gated"
    AUTONOMOUS_HOTL = "autonomous_hotl"


class HitlPolicyConfig(BaseModel):
    """Explicit HITL/HOTL execution triggers, escalation SLAs, and rollout path."""

    mode: HitlMode = HitlMode.HYBRID_RISK_GATED
    dollar_threshold_usd: float = Field(default=500.0, ge=0.0)
    require_approval_for_irreversible_writes: bool = True
    confidence_floor: float = Field(default=0.75, ge=0.0, le=1.0)
    escalate_on_negative_sentiment: bool = True
    approval_timeout_minutes: int = Field(default=20, ge=1, le=1440)
    rollout_path: str = "Shadow (0%) -> Canary (10% HITL) -> Risk-Gated GA"
    trigger_rules: list[str] = Field(
        default_factory=lambda: [
            "Escalate on transactions > $500 or irreversible external writes",
            "Escalate when confidence < 0.75 combined with negative user sentiment",
            "Approval timeout SLA: 20 minutes before safe fallback",
        ]
    )


class EvalStrategyConfig(BaseModel):
    """Rubric-based LLM-as-a-Judge, trajectory eval, and online sampling config."""

    provider_component_id: str = "langfuse_selfhosted"
    enable_llm_judge: bool = False
    judge_model_id: str = "anthropic/claude-haiku-4.5"
    online_sample_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    golden_set_size: int = Field(default=35, ge=10, le=5000)
    ci_runs_per_month: int = Field(default=20, ge=0, le=1000)
    trajectory_eval_enabled: bool = True
    rubric_criteria: list[str] = Field(
        default_factory=lambda: [
            "groundedness",
            "policy_adherence",
            "tool_trajectory_accuracy",
        ]
    )


class TrafficProfile(BaseModel):
    """Request volume and concurrency shape."""

    daily_requests: int = Field(..., ge=1, description="Expected average daily requests.")
    peak_multiplier: float = Field(
        default=3.0, ge=1.0, le=50.0, description="Peak-to-average burst multiplier."
    )
    active_hours_per_day: float = Field(
        default=12.0, gt=0.0, le=24.0, description="Effective active hours per day."
    )
    working_days_per_month: int = Field(
        default=30, ge=1, le=31, description="Operating days per billing month."
    )


class TokenProfile(BaseModel):
    """Per-request token shape and prompt caching behavior."""

    avg_system_prompt_tokens: int = Field(default=1500, ge=0)
    avg_user_input_tokens: int = Field(default=800, ge=1)
    avg_output_tokens: int = Field(default=400, ge=1)
    tool_calls_per_request: int = Field(default=1, ge=0)
    avg_tool_result_tokens: int = Field(default=350, ge=0)
    cache_hit_rate: float = Field(default=0.7, ge=0.0, le=1.0)


class TopologyConfig(BaseModel):
    """Agent execution pattern and model routing settings."""

    pattern: ArchitecturePattern = Field(default=ArchitecturePattern.SINGLE_AGENT)
    primary_model_id: str = Field(..., min_length=1)
    worker_model_id: Optional[str] = Field(default=None)
    num_workers: int = Field(default=2, ge=1, le=10)
    handoffs_per_request: int = Field(
        default=2, ge=1, le=4, description="Bounded by AGENTS.md max_handoffs <= 4."
    )
    parallel_workers: bool = Field(default=True)
    turns_per_request: int = Field(default=2, ge=1, le=20)
    supervisor_overhead_tokens: int = Field(default=300, ge=0)


class WorkloadRequirements(BaseModel):
    """Complete architectural specification for deterministic sizing and stack matching."""

    workload_name: str = Field(default="Enterprise AI Agent", min_length=1)
    traffic: TrafficProfile
    tokens: TokenProfile
    topology: TopologyConfig
    max_latency_ms: float = Field(default=6000.0, gt=0.0)
    compliance_requirements: list[str] = Field(default_factory=list)
    deployment_preference: DeploymentPreference = Field(default=DeploymentPreference.VPC)
    data_residency: str = Field(default="US", min_length=2)
    monthly_budget_usd: Optional[float] = Field(default=None, gt=0.0)
    cloud_provider: str = Field(default="AWS")
    hitl_policy: HitlPolicyConfig = Field(default_factory=HitlPolicyConfig)
    eval_strategy: EvalStrategyConfig = Field(default_factory=EvalStrategyConfig)

    @field_validator("compliance_requirements", mode="before")
    @classmethod
    def _normalize_compliance(cls, value: list[str]) -> list[str]:
        return [item.strip().upper() for item in value if item and item.strip()]

    @field_validator("data_residency", mode="before")
    @classmethod
    def _normalize_residency(cls, value: str) -> str:
        return value.strip().upper()


class ModelPricing(BaseModel):
    """Pricing, latency, and compliance metadata for a 2026 LLM entry."""

    model_id: str
    display_name: str
    provider: str
    tier: str
    input_per_1m_usd: float = Field(..., ge=0.0)
    cached_input_per_1m_usd: float = Field(..., ge=0.0)
    output_per_1m_usd: float = Field(..., ge=0.0)
    supports_prompt_caching: bool = True
    context_window: int = Field(..., gt=0)
    max_output_tokens: int = Field(..., gt=0)
    ttft_ms: float = Field(..., ge=0.0)
    tps: float = Field(..., gt=0.0)
    deployment_modes: list[str] = Field(default_factory=list)
    data_residency: list[str] = Field(default_factory=list)
    compliance_tags: list[str] = Field(default_factory=list)
    max_rpm: int = Field(default=1000, gt=0)
    max_tpm: int = Field(default=1000000, gt=0)


class CatalogComponent(BaseModel):
    """A candidate infrastructure or middleware tool for one of the 6 production slots."""

    id: str
    name: str
    slot: ProductionSlot
    description: str
    deployment_modes: list[str] = Field(default_factory=list)
    compliance_supported: list[str] = Field(default_factory=list)
    data_residency: list[str] = Field(default_factory=list)
    latency_overhead_ms: float = Field(..., ge=0.0)
    base_monthly_usd: float = Field(..., ge=0.0)
    per_1k_requests_usd: float = Field(..., ge=0.0)
    min_rps: float = Field(default=0.0, ge=0.0)
    max_rps: float = Field(..., gt=0.0)
    supports_multi_agent: bool = True
    recommended_for: list[str] = Field(default_factory=list)


class TokenBreakdown(BaseModel):
    """Per-request deterministic token breakdown across primary and worker roles."""

    uncached_input_tokens_per_req: int
    cached_input_tokens_per_req: int
    total_input_tokens_per_req: int
    output_tokens_per_req: int
    total_tokens_per_req: int
    primary_uncached_input_tokens: int
    primary_cached_input_tokens: int
    primary_output_tokens: int
    worker_uncached_input_tokens: int
    worker_cached_input_tokens: int
    worker_output_tokens: int


class TrafficMetrics(BaseModel):
    """Calculated RPS, TPM, and monthly request counts."""

    avg_rps: float
    peak_rps: float
    avg_tpm: float
    peak_tpm: float
    monthly_requests: int


class CostBreakdown(BaseModel):
    """Deterministic LLM cost, prompt-caching savings, and eval judge spend."""

    cost_per_request_usd: float
    daily_llm_usd: float
    monthly_llm_usd: float
    uncached_monthly_llm_usd: float
    monthly_cache_savings_usd: float
    cache_savings_pct: float
    eval_judge_monthly_usd: float = 0.0


class LatencyBreakdown(BaseModel):
    """Deterministic LLM and end-to-end stack latency estimates."""

    llm_latency_ms: float
    stack_overhead_ms: float
    total_p50_latency_ms: float
    estimated_p95_latency_ms: float


class CalculatorResult(BaseModel):
    """Full output from the deterministic workload calculator."""

    pattern: ArchitecturePattern
    primary_model_id: str
    worker_model_id: Optional[str] = None
    traffic: TrafficMetrics
    tokens: TokenBreakdown
    cost: CostBreakdown
    latency: LatencyBreakdown
    exceeds_budget: bool = False


class CompatibilityBadge(BaseModel):
    """A detected compliance, latency, or scale compatibility issue."""

    badge_type: BadgeType
    severity: BadgeSeverity
    slot: ProductionSlot
    component_id: str
    component_name: str
    reason: str


class SlotRecommendation(BaseModel):
    """Selected component, alternatives, cost, and badges for one production slot."""

    slot: ProductionSlot
    selected: CatalogComponent
    alternatives: list[CatalogComponent] = Field(default_factory=list)
    monthly_slot_cost_usd: float
    badges: list[CompatibilityBadge] = Field(default_factory=list)


class StackEvaluation(BaseModel):
    """Complete 6-slot stack evaluation, compatibility badges, and monthly TCO."""

    slots: dict[ProductionSlot, SlotRecommendation]
    badges: list[CompatibilityBadge] = Field(default_factory=list)
    has_compliance_block: bool = False
    has_latency_risk: bool = False
    has_scale_mismatch: bool = False
    total_stack_overhead_ms: float
    monthly_infra_usd: float
    monthly_llm_usd: float
    eval_judge_monthly_usd: float = 0.0
    monthly_total_tco_usd: float
    exceeds_budget: bool = False
    is_production_ready: bool = True


class FinOpsHandoff(BaseModel):
    """Deterministic FinOps sizing and TCO output produced strictly in Python."""

    workload_name: str
    calculator_result: CalculatorResult
    stack_evaluation: StackEvaluation
    budget_cap_usd: Optional[float] = None
    budget_utilization_pct: Optional[float] = None
    cost_optimization_levers: list[str] = Field(default_factory=list)


class StackDesignerInput(BaseModel):
    """Scoped JSON handoff for the Stack Designer worker."""

    workload_name: str
    pattern: ArchitecturePattern
    primary_model_id: str
    worker_model_id: Optional[str] = None
    peak_rps: float
    total_p50_latency_ms: float
    max_latency_ms: float
    deployment_preference: DeploymentPreference
    selected_slots: dict[ProductionSlot, str]
    slot_alternatives: dict[ProductionSlot, list[str]]
    scale_or_latency_badges: list[CompatibilityBadge] = Field(default_factory=list)


class StackDesignerOutput(BaseModel):
    """Structured critique returned by the Stack Designer worker."""

    architectural_summary: str
    slot_justifications: dict[ProductionSlot, str]
    bottlenecks: list[str] = Field(default_factory=list)
    recommended_adjustments: list[str] = Field(default_factory=list)


class SecurityAuditorInput(BaseModel):
    """Scoped JSON handoff for the Security Auditor worker."""

    workload_name: str
    deployment_preference: DeploymentPreference
    data_residency: str
    compliance_requirements: list[str] = Field(default_factory=list)
    selected_slots: dict[ProductionSlot, str]
    primary_model_id: str
    worker_model_id: Optional[str] = None
    compliance_badges: list[CompatibilityBadge] = Field(default_factory=list)
    pii_redaction_required: bool = True


class SecurityAuditorOutput(BaseModel):
    """Structured compliance and isolation critique returned by Security Auditor."""

    posture_rating: Literal["pass", "conditional", "fail"]
    findings: list[str] = Field(default_factory=list)
    required_controls: list[str] = Field(default_factory=list)
    pii_redaction_strategy: str


class EvalPlannerInput(BaseModel):
    """Scoped JSON handoff for the Eval Planner worker."""

    workload_name: str
    pattern: ArchitecturePattern
    primary_model_id: str
    worker_model_id: Optional[str] = None
    handoffs_per_request: int
    tool_calls_per_request: int
    max_latency_ms: float
    observability_component: str
    guardrails_component: str


class EvalPlannerOutput(BaseModel):
    """Structured evaluation and regression gate plan returned by Eval Planner."""

    golden_dataset_size: int = Field(..., ge=1)
    offline_metrics: list[str] = Field(default_factory=list)
    online_slos: list[str] = Field(default_factory=list)
    regression_gates: list[str] = Field(default_factory=list)


class VerificationViolation(BaseModel):
    """A deterministic policy, budget, or isolation violation caught before synthesis."""

    code: str
    severity: BadgeSeverity
    message: str
    blocking: bool = True


class VerificationGateResult(BaseModel):
    """Deterministic pre-synthesis verification gate outcome."""

    passed: bool
    violations: list[VerificationViolation] = Field(default_factory=list)
    checked_rules: list[str] = Field(default_factory=list)


class ArchitectureBlueprint(BaseModel):
    """Synthesized executive architecture blueprint produced by the Supervisor."""

    workload_name: str
    executive_summary: str
    architecture_decisions: list[str] = Field(default_factory=list)
    risk_register: list[str] = Field(default_factory=list)
    rollout_phases: list[str] = Field(default_factory=list)
    finops_summary: str


class SupervisorRunResult(BaseModel):
    """Complete multi-agent orchestration trace, gate decision, and blueprint."""

    handoff_count: int = Field(..., ge=1, le=4)
    handoff_log: list[str] = Field(default_factory=list)
    finops: FinOpsHandoff
    stack_design: StackDesignerOutput
    security_audit: SecurityAuditorOutput
    eval_plan: EvalPlannerOutput
    verification_gate: VerificationGateResult
    synthesis_executed: bool
    blueprint: Optional[ArchitectureBlueprint] = None
