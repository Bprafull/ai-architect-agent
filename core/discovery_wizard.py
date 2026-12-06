"""Pure-Python 12-step Guided Discovery wizard engine and adaptive recommender."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from core.calculator import load_pricing_catalog
from core.schemas import (
    ArchitecturePattern,
    CalculatorResult,
    CatalogComponent,
    DeploymentPreference,
    EvalStrategyConfig,
    HitlMode,
    HitlPolicyConfig,
    ModelPricing,
    ProductionSlot,
    StackEvaluation,
    TokenProfile,
    TopologyConfig,
    TrafficProfile,
    WorkloadRequirements,
)
from core.stack_engine import evaluate_stack, load_catalog


class WizardOption(BaseModel):
    """Single MCQ option card inside a discovery wizard step."""

    id: str
    title: str
    subtitle: str
    badge_hint: str
    category: str = "General"
    patches: dict[str, Any] = Field(default_factory=dict)


class WizardStep(BaseModel):
    """One structured step in the Guided Discovery wizard."""

    step_idx: int = Field(..., ge=0, le=11)
    key: str
    title: str
    question: str
    options: list[WizardOption] = Field(..., min_length=3)


class WizardRecommendation(BaseModel):
    """Adaptive recommendation and 1-line Architect Note for a wizard step."""

    option_id: str
    architect_note: str


class WizardResult(BaseModel):
    """Compiled architectural configuration derived from the wizard answers."""

    requirements: WorkloadRequirements
    slot_overrides: dict[ProductionSlot, str] = Field(default_factory=dict)
    mcp_connectors: list[dict[str, Any]] = Field(default_factory=list)
    action_risk_tier: str = "medium"
    approval_gates: list[str] = Field(default_factory=list)
    launch_gate_mode: str = "strict"


WIZARD_STEPS: tuple[WizardStep, ...] = (
    WizardStep(
        step_idx=0,
        key="domain",
        title="Workload & Domain",
        question="1. Choose one of the 10 enterprise use cases (or Custom from your prompt):",
        options=[
            WizardOption(
                id="support_copilot",
                title="Support Copilot",
                subtitle="B2B ticket triage, CRM lookup & KB-grounded answers",
                badge_hint="Balanced",
                category="CX & Revenue",
                patches={
                    "workload_name": "Enterprise Support Copilot",
                    "avg_system_prompt_tokens": 1500,
                    "avg_user_input_tokens": 700,
                    "avg_output_tokens": 300,
                    "tool_calls_per_request": 2,
                    "avg_tool_result_tokens": 350,
                    "compliance_requirements": ["SOC2", "GDPR"],
                    "mcp_connectors": [
                        {"Connector": "mock_salesforce_crm", "Transport": "MCP stdio", "Auth": "Mock fixture", "pii_scrubbed": True},
                        {"Connector": "mock_zendesk_tickets", "Transport": "MCP stdio", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
            WizardOption(
                id="hipaa_intake",
                title="HIPAA Clinical Intake",
                subtitle="Patient intake summaries with strict PHI/ZDR redaction",
                badge_hint="HIPAA / ZDR",
                category="Regulated & Legal",
                patches={
                    "workload_name": "HIPAA Clinical Intake Agent",
                    "avg_system_prompt_tokens": 1800,
                    "avg_user_input_tokens": 900,
                    "avg_output_tokens": 250,
                    "tool_calls_per_request": 1,
                    "avg_tool_result_tokens": 300,
                    "compliance_requirements": ["HIPAA", "SOC2", "ZDR"],
                    "mcp_connectors": [
                        {"Connector": "mock_ehr_fhir_read", "Transport": "VPC PrivateLink", "Auth": "Scoped read-only", "pii_scrubbed": True},
                        {"Connector": "mock_clinical_guidelines_db", "Transport": "VPC SQL/Vector", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
            WizardOption(
                id="quote_to_cash",
                title="Quote-to-Cash ERP",
                subtitle="Order validation, pricing checks & ERP invoice workflows",
                badge_hint="PCI / Audit",
                category="Ops & Finance",
                patches={
                    "workload_name": "Quote-to-Cash ERP",
                    "avg_system_prompt_tokens": 1400,
                    "avg_user_input_tokens": 650,
                    "avg_output_tokens": 280,
                    "tool_calls_per_request": 3,
                    "avg_tool_result_tokens": 400,
                    "compliance_requirements": ["SOC2", "PCI-DSS"],
                    "mcp_connectors": [
                        {"Connector": "mock_erp_orders_db", "Transport": "VPC MCP", "Auth": "Approval-gated", "pii_scrubbed": True},
                        {"Connector": "mock_billing_ledger", "Transport": "VPC MCP", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
            WizardOption(
                id="devops_copilot",
                title="Engineering & Incident Ops",
                subtitle="Runbook search, incident triage & CI/CD log diagnostics",
                badge_hint="Ops Speed",
                category="Engineering & IT",
                patches={
                    "workload_name": "Engineering & Incident Ops",
                    "avg_system_prompt_tokens": 1200,
                    "avg_user_input_tokens": 800,
                    "avg_output_tokens": 350,
                    "tool_calls_per_request": 2,
                    "avg_tool_result_tokens": 350,
                    "compliance_requirements": ["SOC2"],
                    "mcp_connectors": [
                        {"Connector": "mock_incident_pager_db", "Transport": "MCP stdio", "Auth": "Mock fixture", "pii_scrubbed": True},
                        {"Connector": "mock_runbook_kb", "Transport": "VPC Vector", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
            WizardOption(
                id="legal_contract",
                title="Legal Contract Review",
                subtitle="Clause extraction, redline risk scoring & playbook checks",
                badge_hint="High Context",
                category="Regulated & Legal",
                patches={
                    "workload_name": "Legal Contract Review",
                    "avg_system_prompt_tokens": 2200,
                    "avg_user_input_tokens": 1600,
                    "avg_output_tokens": 400,
                    "tool_calls_per_request": 2,
                    "avg_tool_result_tokens": 450,
                    "compliance_requirements": ["SOC2", "GDPR", "ZDR"],
                    "mcp_connectors": [
                        {"Connector": "mock_clm_clause_vault", "Transport": "VPC PrivateLink", "Auth": "Read-only fixture", "pii_scrubbed": True},
                        {"Connector": "mock_legal_playbook_kb", "Transport": "VPC Vector", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
            WizardOption(
                id="financial_research",
                title="Financial Research Analyst",
                subtitle="10-K/earnings synthesis, ratio checks & citation tracing",
                badge_hint="High Precision",
                category="Ops & Finance",
                patches={
                    "workload_name": "Financial Research Analyst",
                    "avg_system_prompt_tokens": 1800,
                    "avg_user_input_tokens": 1200,
                    "avg_output_tokens": 450,
                    "tool_calls_per_request": 3,
                    "avg_tool_result_tokens": 500,
                    "compliance_requirements": ["SOC2", "ZDR"],
                    "mcp_connectors": [
                        {"Connector": "mock_sec_filings_lakehouse", "Transport": "VPC SQL/Vector", "Auth": "Read-only fixture", "pii_scrubbed": True},
                        {"Connector": "mock_market_metrics_db", "Transport": "VPC MCP", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
            WizardOption(
                id="sales_sdr",
                title="Sales SDR",
                subtitle="Account research, personalized outreach & CRM enrichment",
                badge_hint="High Throughput",
                category="CX & Revenue",
                patches={
                    "workload_name": "Enterprise Sales SDR",
                    "avg_system_prompt_tokens": 1300,
                    "avg_user_input_tokens": 600,
                    "avg_output_tokens": 250,
                    "tool_calls_per_request": 2,
                    "avg_tool_result_tokens": 300,
                    "compliance_requirements": ["SOC2", "GDPR"],
                    "mcp_connectors": [
                        {"Connector": "mock_salesforce_crm", "Transport": "MCP stdio", "Auth": "Approval-gated", "pii_scrubbed": True},
                        {"Connector": "mock_account_intent_db", "Transport": "VPC MCP", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
            WizardOption(
                id="hr_it_desk",
                title="HR/IT Service Desk",
                subtitle="Employee onboarding, policy Q&A & access ticket routing",
                badge_hint="Internal Ops",
                category="Engineering & IT",
                patches={
                    "workload_name": "HR & IT Service Desk",
                    "avg_system_prompt_tokens": 1400,
                    "avg_user_input_tokens": 600,
                    "avg_output_tokens": 250,
                    "tool_calls_per_request": 2,
                    "avg_tool_result_tokens": 300,
                    "compliance_requirements": ["SOC2", "GDPR"],
                    "mcp_connectors": [
                        {"Connector": "mock_workday_hr_read", "Transport": "VPC MCP", "Auth": "Read-only fixture", "pii_scrubbed": True},
                        {"Connector": "mock_itsm_tickets", "Transport": "MCP stdio", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
            WizardOption(
                id="ecommerce_refund",
                title="E-Commerce Refund Concierge",
                subtitle="Order verification, policy eligibility & threshold-gated refunds",
                badge_hint="HITL / PCI",
                category="CX & Revenue",
                patches={
                    "workload_name": "E-Commerce Refund Concierge",
                    "avg_system_prompt_tokens": 1400,
                    "avg_user_input_tokens": 650,
                    "avg_output_tokens": 240,
                    "tool_calls_per_request": 2,
                    "avg_tool_result_tokens": 300,
                    "compliance_requirements": ["SOC2", "PCI-DSS"],
                    "mcp_connectors": [
                        {"Connector": "mock_orders_returns_db", "Transport": "VPC MCP", "Auth": "Approval-gated", "pii_scrubbed": True},
                        {"Connector": "mock_zendesk_tickets", "Transport": "MCP stdio", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
            WizardOption(
                id="supply_chain",
                title="Supply Chain Planning",
                subtitle="Inventory anomaly triage, supplier lead times & PO simulations",
                badge_hint="Multi-Tool",
                category="Ops & Finance",
                patches={
                    "workload_name": "Supply Chain Planning Agent",
                    "avg_system_prompt_tokens": 1600,
                    "avg_user_input_tokens": 800,
                    "avg_output_tokens": 320,
                    "tool_calls_per_request": 3,
                    "avg_tool_result_tokens": 400,
                    "compliance_requirements": ["SOC2"],
                    "mcp_connectors": [
                        {"Connector": "mock_inventory_erp_db", "Transport": "VPC SQL/Vector", "Auth": "Read-only fixture", "pii_scrubbed": True},
                        {"Connector": "mock_supplier_sla_kb", "Transport": "VPC Vector", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
            WizardOption(
                id="custom_workload",
                title="Custom (Plain-English Prompt)",
                subtitle="Synthesized constraints & mock connectors from your prompt",
                badge_hint="Custom",
                category="Custom",
                patches={
                    "workload_name": "Custom Enterprise AI Agent",
                    "avg_system_prompt_tokens": 1500,
                    "avg_user_input_tokens": 700,
                    "avg_output_tokens": 300,
                    "tool_calls_per_request": 2,
                    "avg_tool_result_tokens": 350,
                    "compliance_requirements": ["SOC2"],
                    "mcp_connectors": [
                        {"Connector": "mock_custom_api", "Transport": "MCP stdio", "Auth": "Mock fixture", "pii_scrubbed": True},
                        {"Connector": "mock_custom_kb", "Transport": "VPC Vector", "Auth": "Mock fixture", "pii_scrubbed": True},
                    ],
                },
            ),
        ],
    ),
    WizardStep(
        step_idx=1,
        key="volume",
        title="Monthly Volume",
        question="2. What monthly request volume do you expect at launch?",
        options=[
            WizardOption(
                id="pilot_30k",
                title="Pilot (~30K req/mo)",
                subtitle="1,000 requests/day — internal beta or department pilot",
                badge_hint="1k/day",
                patches={"daily_requests": 1_000, "working_days_per_month": 30},
            ),
            WizardOption(
                id="growth_360k",
                title="Departmental (~360K req/mo)",
                subtitle="12,000 requests/day — steady production team load",
                badge_hint="12k/day",
                patches={"daily_requests": 12_000, "working_days_per_month": 30},
            ),
            WizardOption(
                id="enterprise_750k",
                title="Enterprise (~750K req/mo)",
                subtitle="25,000 requests/day — multi-region org rollout",
                badge_hint="25k/day",
                patches={"daily_requests": 25_000, "working_days_per_month": 30},
            ),
            WizardOption(
                id="high_scale_3m",
                title="High-Scale (~3M req/mo)",
                subtitle="100,000 requests/day — high-concurrency customer traffic",
                badge_hint="100k/day",
                patches={"daily_requests": 100_000, "working_days_per_month": 30},
            ),
        ],
    ),
    WizardStep(
        step_idx=2,
        key="spikiness",
        title="Traffic Spikiness",
        question="3. How spiky is your daily traffic distribution?",
        options=[
            WizardOption(
                id="steady_24h",
                title="Steady Global (2.0x)",
                subtitle="24 active hrs/day — smooth worldwide demand",
                badge_hint="2.0x Peak",
                patches={"peak_multiplier": 2.0, "active_hours_per_day": 24.0},
            ),
            WizardOption(
                id="business_12h",
                title="Business Hours (3.0x)",
                subtitle="12 active hrs/day — standard daytime burstiness",
                badge_hint="3.0x Peak",
                patches={"peak_multiplier": 3.0, "active_hours_per_day": 12.0},
            ),
            WizardOption(
                id="bursty_8h",
                title="Bursty Shift (5.0x)",
                subtitle="8 active hrs/day — sharp morning/EOD traffic spikes",
                badge_hint="5.0x Peak",
                patches={"peak_multiplier": 5.0, "active_hours_per_day": 8.0},
            ),
        ],
    ),
    WizardStep(
        step_idx=3,
        key="latency_sla",
        title="Latency SLA",
        question="4. What end-to-end latency SLA must this agent satisfy?",
        options=[
            WizardOption(
                id="realtime_2s",
                title="Interactive Sub-2s (2.0s)",
                subtitle="Snappy real-time chat requiring minimal tool hops",
                badge_hint="<2.0s SLA",
                patches={"max_latency_ms": 2_000.0},
            ),
            WizardOption(
                id="responsive_6s",
                title="Responsive Copilot (6.0s)",
                subtitle="Interactive assistant with 1–2 fast tool lookups",
                badge_hint="6.0s SLA",
                patches={"max_latency_ms": 6_000.0},
            ),
            WizardOption(
                id="workflow_15s",
                title="Multi-Step Agent (15.0s)",
                subtitle="Parallel worker fan-out with verified synthesis",
                badge_hint="15s SLA",
                patches={"max_latency_ms": 15_000.0},
            ),
            WizardOption(
                id="async_30s",
                title="Async Batch / Deep Ops (30.0s)",
                subtitle="Background workflow where accuracy outweighs speed",
                badge_hint="30s SLA",
                patches={"max_latency_ms": 30_000.0},
            ),
        ],
    ),
    WizardStep(
        step_idx=4,
        key="topology",
        title="Orchestration Topology",
        question="5. Which agent execution topology fits this workflow?",
        options=[
            WizardOption(
                id="single_agent",
                title="Single Agent Loop",
                subtitle="1–2 turns; lowest latency and token amplification",
                badge_hint="Fastest",
                patches={
                    "pattern": ArchitecturePattern.SINGLE_AGENT,
                    "turns_per_request": 2,
                    "slot_overrides": {"orchestration": "python_threadpool_runtime"},
                },
            ),
            WizardOption(
                id="sup_workers_2",
                title="Supervisor + 2 Parallel Workers",
                subtitle="ThreadPoolExecutor fan-out with 2 bounded handoffs",
                badge_hint="Balanced",
                patches={
                    "pattern": ArchitecturePattern.SUPERVISOR_WORKERS,
                    "num_workers": 2,
                    "handoffs_per_request": 2,
                    "parallel_workers": True,
                    "supervisor_overhead_tokens": 250,
                    "slot_overrides": {"orchestration": "python_threadpool_runtime"},
                },
            ),
            WizardOption(
                id="sup_workers_4",
                title="Supervisor + 4 Parallel Workers",
                subtitle="Max bounded fan-out (<=4 handoffs) at higher RPS",
                badge_hint="Deep Fan-Out",
                patches={
                    "pattern": ArchitecturePattern.SUPERVISOR_WORKERS,
                    "num_workers": 4,
                    "handoffs_per_request": 4,
                    "parallel_workers": True,
                    "supervisor_overhead_tokens": 250,
                    "slot_overrides": {"orchestration": "fastapi_async_orchestrator"},
                },
            ),
            WizardOption(
                id="durable_temporal",
                title="Durable Temporal Supervisor",
                subtitle="Stateful retries & checkpointed multi-agent execution",
                badge_hint="Durable",
                patches={
                    "pattern": ArchitecturePattern.SUPERVISOR_WORKERS,
                    "num_workers": 3,
                    "handoffs_per_request": 3,
                    "parallel_workers": True,
                    "supervisor_overhead_tokens": 250,
                    "slot_overrides": {"orchestration": "temporal_durable_agents"},
                },
            ),
        ],
    ),
    WizardStep(
        step_idx=5,
        key="cloud_deployment",
        title="Cloud & Managed Services",
        question="6. Which cloud provider and managed agent runtime do you want to deploy on?",
        options=[
            WizardOption(
                id="aws_bedrock_agentcore",
                title="AWS Bedrock AgentCore Runtime V2",
                subtitle="AWS managed microVM agent runtime with PrivateLink & IAM",
                badge_hint="AWS Managed",
                patches={
                    "cloud_provider": "AWS",
                    "deployment_preference": DeploymentPreference.VPC,
                    "slot_overrides": {
                        "llm_gateway": "openrouter_enterprise",
                        "deployment": "aws_bedrock_agentcore",
                    },
                },
            ),
            WizardOption(
                id="aws_ecs_fargate",
                title="AWS ECS Fargate (Private VPC)",
                subtitle="Containerized AWS private subnets with PrivateLink egress",
                badge_hint="AWS VPC",
                patches={
                    "cloud_provider": "AWS",
                    "deployment_preference": DeploymentPreference.VPC,
                    "slot_overrides": {
                        "llm_gateway": "openrouter_enterprise",
                        "deployment": "aws_ecs_fargate_vpc",
                    },
                },
            ),
            WizardOption(
                id="azure_foundry",
                title="Microsoft Azure Foundry / Container Apps",
                subtitle="Azure Foundry Agent Service with Entra ID & Private Link",
                badge_hint="Azure",
                patches={
                    "cloud_provider": "Azure",
                    "deployment_preference": DeploymentPreference.VPC,
                    "slot_overrides": {
                        "llm_gateway": "openrouter_enterprise",
                        "deployment": "azure_foundry_agent",
                    },
                },
            ),
            WizardOption(
                id="gcp_vertex",
                title="GCP Vertex AI Agent Engine / Cloud Run",
                subtitle="Google Cloud managed runtime with VPC-SC perimeter",
                badge_hint="GCP",
                patches={
                    "cloud_provider": "GCP",
                    "deployment_preference": DeploymentPreference.VPC,
                    "slot_overrides": {
                        "llm_gateway": "openrouter_enterprise",
                        "deployment": "gcp_vertex_agent_engine",
                    },
                },
            ),
            WizardOption(
                id="databricks_mosaic",
                title="Databricks Mosaic AI + Unity Catalog",
                subtitle="Lakehouse-native agent serving with Unity Catalog governance",
                badge_hint="Databricks",
                patches={
                    "cloud_provider": "Databricks",
                    "deployment_preference": DeploymentPreference.VPC,
                    "slot_overrides": {
                        "llm_gateway": "litellm_proxy_vpc",
                        "deployment": "databricks_mosaic_agent",
                    },
                },
            ),
            WizardOption(
                id="on_prem_k8s",
                title="Self-Hosted Kubernetes / On-Prem",
                subtitle="Customer-hosted K8s with strict air-gapped sovereignty",
                badge_hint="On-Prem",
                patches={
                    "cloud_provider": "On-Prem",
                    "deployment_preference": DeploymentPreference.ON_PREM,
                    "slot_overrides": {
                        "llm_gateway": "litellm_proxy_vpc",
                        "deployment": "onprem_k8s_cluster",
                    },
                },
            ),
        ],
    ),
    WizardStep(
        step_idx=6,
        key="security",
        title="Security, VPC & Residency",
        question="7. What network isolation and regional data residency boundary applies?",
        options=[
            WizardOption(
                id="saas_standard",
                title="Managed SaaS (US)",
                subtitle="Managed cloud endpoints for non-regulated prototypes",
                badge_hint="SaaS",
                patches={
                    "deployment_preference": DeploymentPreference.SAAS,
                    "data_residency": "US",
                },
            ),
            WizardOption(
                id="vpc_us",
                title="Private VPC (US Residency)",
                subtitle="Private subnets, PrivateLink egress & HIPAA/PCI isolation",
                badge_hint="VPC US",
                patches={
                    "deployment_preference": DeploymentPreference.VPC,
                    "data_residency": "US",
                },
            ),
            WizardOption(
                id="vpc_eu",
                title="Private VPC (EU Residency)",
                subtitle="Strict EU regional residency for GDPR & PCI-DSS",
                badge_hint="VPC EU",
                patches={
                    "deployment_preference": DeploymentPreference.VPC,
                    "data_residency": "EU",
                    "compliance_requirements": ["SOC2", "GDPR"],
                    "slot_overrides": {"llm_gateway": "litellm_proxy_vpc"},
                },
            ),
            WizardOption(
                id="on_prem_airgapped",
                title="On-Premises / Air-Gapped",
                subtitle="Zero third-party SaaS egress; local cluster boundaries",
                badge_hint="Air-Gapped",
                patches={
                    "deployment_preference": DeploymentPreference.ON_PREM,
                    "data_residency": "US",
                    "slot_overrides": {
                        "llm_gateway": "litellm_proxy_vpc",
                        "deployment": "onprem_k8s_cluster",
                    },
                },
            ),
        ],
    ),
    WizardStep(
        step_idx=7,
        key="knowledge_base",
        title="Knowledge Base & Memory",
        question="8. How large is your retrieval corpus and concurrency target?",
        options=[
            WizardOption(
                id="light_sqlite",
                title="Compact KB (<50K docs)",
                subtitle="Embedded SQLite FTS5 ($0/mo, single-node up to 15 RPS)",
                badge_hint="$0/mo",
                patches={
                    "cache_hit_rate": 0.70,
                    "slot_overrides": {"memory_retrieval": "sqlite_fts_local"},
                },
            ),
            WizardOption(
                id="prod_pgvector",
                title="Production RAG (50K–2M docs)",
                subtitle="PostgreSQL + pgvector with ACID & row-level security",
                badge_hint="600 RPS",
                patches={
                    "cache_hit_rate": 0.75,
                    "slot_overrides": {"memory_retrieval": "pgvector_postgres"},
                },
            ),
            WizardOption(
                id="scale_qdrant",
                title="High-Scale Vector (>2M docs)",
                subtitle="Dedicated Qdrant cluster for sub-20ms filtered search",
                badge_hint="5k RPS",
                patches={
                    "cache_hit_rate": 0.80,
                    "slot_overrides": {"memory_retrieval": "qdrant_cluster"},
                },
            ),
        ],
    ),
    WizardStep(
        step_idx=8,
        key="hitl_policy",
        title="HITL Execution Policy",
        question="9. Which Human-in-the-Loop (HITL) execution & escalation policy should govern actions?",
        options=[
            WizardOption(
                id="full_hitl",
                title="Full HITL (Every Action)",
                subtitle="Human sign-off on all writes; 15 min SLA; strict audit queue",
                badge_hint="100% Gate",
                patches={
                    "action_risk_tier": "high",
                    "approval_gates": [
                        "Mandatory human approval on all external writes/responses",
                        "Automated pre-LLM PII redaction",
                        "15-minute approval timeout SLA with safe fallback",
                    ],
                    "hitl_policy": {
                        "mode": HitlMode.FULL_HITL,
                        "dollar_threshold_usd": 0.0,
                        "require_approval_for_irreversible_writes": True,
                        "confidence_floor": 0.95,
                        "escalate_on_negative_sentiment": True,
                        "approval_timeout_minutes": 15,
                        "rollout_path": "Shadow (0%) -> 100% HITL Review -> Audited Narrow Auto",
                        "trigger_rules": [
                            "Require human approval on every external write or customer mutation",
                            "Escalate whenever confidence < 0.95 or negative sentiment detected",
                            "Approval timeout SLA: 15 min before safe ticket escalation",
                        ],
                    },
                    "slot_overrides": {"guardrails": "regex_presidio_local"},
                },
            ),
            WizardOption(
                id="hybrid_risk_gated",
                title="Hybrid Risk-Gated HITL + HOTL",
                subtitle="Auto low-risk; escalate >$500, irreversible writes, or low conf + neg sentiment (20m SLA)",
                badge_hint="Recommended",
                patches={
                    "action_risk_tier": "medium",
                    "approval_gates": [
                        "Auto-approve read-only & <=$500 low-risk actions",
                        "Human gate on >$500, irreversible writes, or conf <0.75 + negative sentiment",
                        "20-minute approval timeout SLA",
                    ],
                    "hitl_policy": {
                        "mode": HitlMode.HYBRID_RISK_GATED,
                        "dollar_threshold_usd": 500.0,
                        "require_approval_for_irreversible_writes": True,
                        "confidence_floor": 0.75,
                        "escalate_on_negative_sentiment": True,
                        "approval_timeout_minutes": 20,
                        "rollout_path": "Shadow (0%) -> Canary (10% HITL) -> Risk-Gated GA",
                        "trigger_rules": [
                            "Dollar threshold: human approval required above $500",
                            "Irreversible writes (refunds, ERP commits, PHI edits) require HITL confirmation",
                            "Multi-signal trigger: confidence < 0.75 + negative sentiment routes to HITL",
                            "Approval timeout SLA: 20 min before safe read-only fallback",
                        ],
                    },
                    "slot_overrides": {"guardrails": "regex_presidio_local"},
                },
            ),
            WizardOption(
                id="autonomous_hotl",
                title="Autonomous HOTL / HOOTL",
                subtitle="Autonomous execution with async exception audit >$5,000 (30m SLA)",
                badge_hint="Autonomous",
                patches={
                    "action_risk_tier": "low",
                    "approval_gates": [
                        "Autonomous execution within deterministic policy guardrails",
                        "Async HOTL/HOOTL audit alert on >$5,000 anomalies (30m SLA)",
                    ],
                    "hitl_policy": {
                        "mode": HitlMode.AUTONOMOUS_HOTL,
                        "dollar_threshold_usd": 5000.0,
                        "require_approval_for_irreversible_writes": False,
                        "confidence_floor": 0.60,
                        "escalate_on_negative_sentiment": False,
                        "approval_timeout_minutes": 30,
                        "rollout_path": "Shadow (0%) -> 5% Canary -> Autonomous HOTL/HOOTL",
                        "trigger_rules": [
                            "Autonomous execution for standard policy-compliant actions",
                            "Async HOTL exception alert on transactions > $5,000 or confidence < 0.60",
                            "Exception review SLA: 30 min async audit loop",
                        ],
                    },
                    "slot_overrides": {"guardrails": "regex_presidio_local"},
                },
            ),
        ],
    ),
    WizardStep(
        step_idx=9,
        key="eval_strategy",
        title="Evals & LLM-as-a-Judge",
        question="10. Select your LLM-as-a-Judge, trajectory eval, and online trace sampling stack:",
        options=[
            WizardOption(
                id="langfuse_judge",
                title="Langfuse LLM-as-a-Judge",
                subtitle="Rubric scoring + 35-case human calibration + 5% online trace sampling",
                badge_hint="5% Sample",
                patches={
                    "slot_overrides": {"observability": "langfuse_llm_judge"},
                    "eval_strategy": {
                        "provider_component_id": "langfuse_llm_judge",
                        "enable_llm_judge": True,
                        "judge_model_id": "anthropic/claude-haiku-4.5",
                        "online_sample_rate": 0.05,
                        "golden_set_size": 35,
                        "ci_runs_per_month": 20,
                        "trajectory_eval_enabled": True,
                        "rubric_criteria": ["groundedness", "policy_adherence", "tool_trajectory_accuracy"],
                    },
                },
            ),
            WizardOption(
                id="deepeval_geval",
                title="DeepEval G-Eval + Trajectory",
                subtitle="50-case golden calibration, G-Eval rubrics & pytest CI gates (5% sample)",
                badge_hint="G-Eval + CI",
                patches={
                    "slot_overrides": {"observability": "deepeval_geval_trajectory"},
                    "eval_strategy": {
                        "provider_component_id": "deepeval_geval_trajectory",
                        "enable_llm_judge": True,
                        "judge_model_id": "anthropic/claude-haiku-4.5",
                        "online_sample_rate": 0.05,
                        "golden_set_size": 50,
                        "ci_runs_per_month": 30,
                        "trajectory_eval_enabled": True,
                        "rubric_criteria": ["task_completion", "trajectory_efficiency", "hallucination_rate"],
                    },
                },
            ),
            WizardOption(
                id="databricks_mlflow",
                title="Databricks MLflow Agent Eval",
                subtitle="Unity Catalog governed 40-case golden set + 10% online LLM judge",
                badge_hint="10% Sample",
                patches={
                    "slot_overrides": {"observability": "databricks_mlflow_eval"},
                    "eval_strategy": {
                        "provider_component_id": "databricks_mlflow_eval",
                        "enable_llm_judge": True,
                        "judge_model_id": "anthropic/claude-haiku-4.5",
                        "online_sample_rate": 0.10,
                        "golden_set_size": 40,
                        "ci_runs_per_month": 25,
                        "trajectory_eval_enabled": True,
                        "rubric_criteria": ["groundedness", "safety_compliance", "tool_trajectory_accuracy"],
                    },
                },
            ),
            WizardOption(
                id="arize_phoenix",
                title="Arize Phoenix + CI Gates",
                subtitle="OTel span trajectory eval + 30-case golden calibration + 10% sampling",
                badge_hint="OTel + Judge",
                patches={
                    "slot_overrides": {"observability": "arize_phoenix_ci"},
                    "eval_strategy": {
                        "provider_component_id": "arize_phoenix_ci",
                        "enable_llm_judge": True,
                        "judge_model_id": "anthropic/claude-haiku-4.5",
                        "online_sample_rate": 0.10,
                        "golden_set_size": 30,
                        "ci_runs_per_month": 20,
                        "trajectory_eval_enabled": True,
                        "rubric_criteria": ["groundedness", "drift_score", "tool_trajectory_accuracy"],
                    },
                },
            ),
        ],
    ),
    WizardStep(
        step_idx=10,
        key="model_strategy",
        title="Model Strategy",
        question="11. Which OpenRouter / hosting model strategy fits your quality & cost goals?",
        options=[
            WizardOption(
                id="speed_flash",
                title="Ultra-Fast Economy (Gemini 2.5 Flash)",
                subtitle="210ms TTFT & lowest $/1M token cost",
                badge_hint="Fastest",
                patches={
                    "primary_model_id": "google/gemini-2.5-flash",
                    "worker_model_id": "google/gemini-2.5-flash",
                },
            ),
            WizardOption(
                id="tiered_sonnet_haiku",
                title="Tiered (Sonnet 4.6 + Haiku 4.5)",
                subtitle="Balanced frontier supervisor with fast Haiku workers",
                badge_hint="Recommended",
                patches={
                    "primary_model_id": "anthropic/claude-sonnet-4.6",
                    "worker_model_id": "anthropic/claude-haiku-4.5",
                },
            ),
            WizardOption(
                id="frontier_gpt5",
                title="Frontier (GPT-5.2 + GPT-5 Mini)",
                subtitle="High reasoning precision with FedRAMP & HIPAA tags",
                badge_hint="Frontier",
                patches={
                    "primary_model_id": "openai/gpt-5.2",
                    "worker_model_id": "openai/gpt-5-mini",
                },
            ),
            WizardOption(
                id="sovereign_llama",
                title="Self-Hosted Sovereign (Llama 4 Maverick)",
                subtitle="VPC / On-Prem vLLM weights with zero external API calls",
                badge_hint="On-Prem LLM",
                patches={
                    "primary_model_id": "meta-llama/llama-4-maverick-selfhosted",
                    "worker_model_id": "meta-llama/llama-4-maverick-selfhosted",
                },
            ),
        ],
    ),
    WizardStep(
        step_idx=11,
        key="budget_launch",
        title="Budget Cap & Launch Gate",
        question="12. What monthly TCO budget cap should govern the verification gate?",
        options=[
            WizardOption(
                id="lean_3k",
                title="Lean Cap ($3,000/mo)",
                subtitle="Cost-capped pilot with strict TCO guard",
                badge_hint="$3k Cap",
                patches={"monthly_budget_usd": 3_000.0, "launch_gate_mode": "strict"},
            ),
            WizardOption(
                id="standard_15k",
                title="Standard Production ($15,000/mo)",
                subtitle="Balanced production cap including LLM + Infra + Judge evals",
                badge_hint="$15k Cap",
                patches={"monthly_budget_usd": 15_000.0, "launch_gate_mode": "strict"},
            ),
            WizardOption(
                id="enterprise_40k",
                title="Enterprise Scale ($40,000/mo)",
                subtitle="High-throughput headroom for multi-region scale",
                badge_hint="$40k Cap",
                patches={"monthly_budget_usd": 40_000.0, "launch_gate_mode": "strict"},
            ),
            WizardOption(
                id="sandbox_100k",
                title="Sandbox Exploration ($100,000/mo)",
                subtitle="Unconstrained architecture prototyping cap",
                badge_hint="$100k Cap",
                patches={"monthly_budget_usd": 100_000.0, "launch_gate_mode": "sandbox"},
            ),
        ],
    ),
)

_STEP_BY_KEY: dict[str, WizardStep] = {step.key: step for step in WIZARD_STEPS}


def get_default_wizard_answers() -> dict[str, str]:
    """Return balanced enterprise defaults across all 12 wizard steps."""
    return {
        "domain": "support_copilot",
        "volume": "growth_360k",
        "spikiness": "business_12h",
        "latency_sla": "workflow_15s",
        "topology": "sup_workers_2",
        "cloud_deployment": "aws_ecs_fargate",
        "security": "vpc_us",
        "knowledge_base": "prod_pgvector",
        "hitl_policy": "hybrid_risk_gated",
        "eval_strategy": "langfuse_judge",
        "model_strategy": "tiered_sonnet_haiku",
        "budget_launch": "standard_15k",
    }


def get_recommended_option(
    step_idx: int,
    answers: dict[str, str],
    tailored_overrides: Optional[dict[str, str]] = None,
    tailored_notes: Optional[dict[str, str]] = None,
) -> WizardRecommendation:
    """Adaptively recommend the best option for step_idx based on prior answers or intent plan."""
    if step_idx < 0 or step_idx >= len(WIZARD_STEPS):
        raise ValueError(
            f"step_idx must be between 0 and {len(WIZARD_STEPS) - 1}; got {step_idx}."
        )

    step = WIZARD_STEPS[step_idx]
    valid_ids = {opt.id for opt in step.options}
    if tailored_overrides and step.key in tailored_overrides:
        override_id = tailored_overrides[step.key]
        if override_id in valid_ids:
            note = (
                (tailored_notes or {}).get(step.key)
                or f"Tailored to your prompt requirements ({override_id})."
            )
            return WizardRecommendation(option_id=override_id, architect_note=note)

    domain = answers.get("domain", "support_copilot")
    volume = answers.get("volume", "growth_360k")
    spikiness = answers.get("spikiness", "business_12h")
    latency_sla = answers.get("latency_sla", "workflow_15s")
    cloud_dep = answers.get("cloud_deployment", "aws_ecs_fargate")
    security = answers.get("security", "vpc_us")
    model_strategy = answers.get("model_strategy", "tiered_sonnet_haiku")

    if step_idx == 0:
        return WizardRecommendation(
            option_id="support_copilot",
            architect_note="Support Copilot starts with balanced multi-agent caching and zero SLA warnings.",
        )

    if step_idx == 1:
        if domain in ("quote_to_cash", "ecommerce_refund", "supply_chain"):
            return WizardRecommendation(
                option_id="enterprise_750k",
                architect_note="High-volume commerce/ERP workflows typically run ~750K monthly requests.",
            )
        return WizardRecommendation(
            option_id="growth_360k",
            architect_note="12,000 req/day (~360K/mo) gives realistic production sizing without over-provisioning.",
        )

    if step_idx == 2:
        if volume == "high_scale_3m":
            return WizardRecommendation(
                option_id="steady_24h",
                architect_note="3M/mo traffic usually spreads across 24h global shifts to keep peak RPS manageable.",
            )
        return WizardRecommendation(
            option_id="business_12h",
            architect_note="3.0x business-hours burst captures realistic daytime concurrency peaks.",
        )

    if step_idx == 3:
        if domain in ("hipaa_intake", "ecommerce_refund", "hr_it_desk"):
            return WizardRecommendation(
                option_id="responsive_6s",
                architect_note="Interactive intake and service-desk flows work best under a 6.0s SLA.",
            )
        return WizardRecommendation(
            option_id="workflow_15s",
            architect_note="15.0s SLA accommodates parallel tool execution and synthesis without P95 warnings.",
        )

    if step_idx == 4:
        if latency_sla == "realtime_2s":
            return WizardRecommendation(
                option_id="single_agent",
                architect_note="Sub-2.0s SLA strongly favors Single Agent to eliminate multi-hop orchestration overhead.",
            )
        if domain == "hipaa_intake" and latency_sla in ("realtime_2s", "responsive_6s"):
            return WizardRecommendation(
                option_id="single_agent",
                architect_note="HIPAA intake under <=6s SLA runs cleanest and cheapest as a Single Agent.",
            )
        return WizardRecommendation(
            option_id="sup_workers_2",
            architect_note="Supervisor + 2 parallel workers balances tool fan-out with low critical-path latency.",
        )

    if step_idx == 5:
        if domain in ("financial_research", "supply_chain"):
            return WizardRecommendation(
                option_id="databricks_mosaic",
                architect_note="Data-intensive lakehouse analytics pair naturally with Databricks Mosaic AI + Unity Catalog.",
            )
        if domain == "hipaa_intake":
            return WizardRecommendation(
                option_id="aws_bedrock_agentcore",
                architect_note="AWS Bedrock AgentCore Runtime V2 provides isolated microVMs and HIPAA PrivateLink boundaries.",
            )
        return WizardRecommendation(
            option_id="aws_ecs_fargate",
            architect_note="AWS ECS Fargate (Private VPC) delivers low 8ms overhead with strong compliance coverage.",
        )

    if step_idx == 6:
        if cloud_dep == "on_prem_k8s":
            return WizardRecommendation(
                option_id="on_prem_airgapped",
                architect_note="On-Premises K8s requires air-gapped isolation and local LiteLLM gateway routing.",
            )
        if domain == "hipaa_intake":
            return WizardRecommendation(
                option_id="vpc_us",
                architect_note="HIPAA requires Private VPC (or On-Prem) isolation; SaaS-only paths trigger Compliance Block.",
            )
        if domain == "quote_to_cash":
            return WizardRecommendation(
                option_id="vpc_eu",
                architect_note="Quote-to-Cash PCI/GDPR workflows align cleanly with Private VPC (EU Residency).",
            )
        return WizardRecommendation(
            option_id="vpc_us",
            architect_note="Private VPC (US) isolates customer PII inside private subnets with zero compliance blocks.",
        )

    if step_idx == 7:
        if volume == "high_scale_3m" or (volume == "enterprise_750k" and spikiness == "bursty_8h"):
            return WizardRecommendation(
                option_id="scale_qdrant",
                architect_note="High peak RPS exceeds SQLite (15 RPS); Qdrant scales cleanly to 5,000 RPS.",
            )
        if volume == "pilot_30k" and answers.get("topology") == "single_agent":
            return WizardRecommendation(
                option_id="light_sqlite",
                architect_note="Pilot volume with Single Agent fits zero-cost SQLite FTS5 (<=15 RPS).",
            )
        return WizardRecommendation(
            option_id="prod_pgvector",
            architect_note="PostgreSQL + pgvector supports multi-agent concurrency, VPC isolation, and 600 RPS headroom.",
        )

    if step_idx == 8:
        if domain in ("hipaa_intake", "legal_contract"):
            return WizardRecommendation(
                option_id="full_hitl",
                architect_note="Clinical and legal workflows benefit from Full HITL sign-off (15m SLA) during initial rollout.",
            )
        return WizardRecommendation(
            option_id="hybrid_risk_gated",
            architect_note="Hybrid Risk-Gated HITL + HOTL auto-runs safe reads and escalates >$500, irreversible writes, or low-conf + negative sentiment.",
        )

    if step_idx == 9:
        if cloud_dep == "databricks_mosaic":
            return WizardRecommendation(
                option_id="databricks_mlflow",
                architect_note="Databricks Mosaic AI integrates directly with MLflow Agent Eval and Unity Catalog.",
            )
        if domain in ("quote_to_cash", "devops_copilot"):
            return WizardRecommendation(
                option_id="deepeval_geval",
                architect_note="DeepEval G-Eval + Trajectory enforces strict CI regression gates across multi-tool workflows.",
            )
        return WizardRecommendation(
            option_id="langfuse_judge",
            architect_note="Langfuse LLM-as-a-Judge pairs 35-case golden calibration with 5% online trace sampling.",
        )

    if step_idx == 10:
        if security == "on_prem_airgapped" or cloud_dep == "on_prem_k8s":
            return WizardRecommendation(
                option_id="sovereign_llama",
                architect_note="On-Premises isolation requires self-hosted Llama 4 Maverick to avoid cloud-model blocks.",
            )
        if latency_sla == "realtime_2s":
            return WizardRecommendation(
                option_id="speed_flash",
                architect_note="Sub-2.0s SLA requires Gemini 2.5 Flash (210ms TTFT, 210 TPS) to stay inside latency budget.",
            )
        if domain in ("quote_to_cash", "legal_contract", "financial_research"):
            return WizardRecommendation(
                option_id="frontier_gpt5",
                architect_note="GPT-5.2 + GPT-5 Mini provides frontier reasoning for complex financial/legal accuracy.",
            )
        return WizardRecommendation(
            option_id="tiered_sonnet_haiku",
            architect_note="Claude Sonnet 4.6 + Haiku 4.5 balances strong synthesis quality with fast, low-cost workers.",
        )

    # step_idx == 11
    if volume == "high_scale_3m" or domain in ("quote_to_cash", "financial_research"):
        return WizardRecommendation(
            option_id="enterprise_40k",
            architect_note="Enterprise traffic requires a $40k/mo budget cap covering LLM, infra, and eval judge spend.",
        )
    if volume == "pilot_30k" and model_strategy == "speed_flash":
        return WizardRecommendation(
            option_id="lean_3k",
            architect_note="Pilot volume on Gemini Flash fits comfortably inside the $3,000/mo budget cap.",
        )
    return WizardRecommendation(
        option_id="standard_15k",
        architect_note="$15,000/mo provides safe production headroom across LLM, infra, and LLM-as-a-Judge evals.",
    )


def apply_wizard_answers(
    answers: dict[str, str],
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
    catalog: Optional[list[CatalogComponent]] = None,
    custom_workload_name: Optional[str] = None,
    custom_mcp_connectors: Optional[list[dict[str, Any]]] = None,
    custom_compliance: Optional[list[str]] = None,
) -> WizardResult:
    """Compile the 12 wizard step answers into WorkloadRequirements, slot_overrides, and policies."""
    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()
    components = catalog if catalog is not None else load_catalog()
    valid_comp_ids = {comp.id: comp for comp in components}

    merged_answers = get_default_wizard_answers()
    merged_answers.update({k: v for k, v in answers.items() if k in _STEP_BY_KEY})

    scalar_patches: dict[str, Any] = {}
    compliance_set: list[str] = []
    slot_overrides: dict[ProductionSlot, str] = {}
    mcp_connectors: list[dict[str, Any]] = []
    approval_gates: list[str] = []
    action_risk_tier = "medium"
    launch_gate_mode = "strict"
    hitl_dict: dict[str, Any] = {}
    eval_dict: dict[str, Any] = {}

    for step in WIZARD_STEPS:
        selected_id = merged_answers.get(step.key, step.options[0].id)
        option = next(
            (opt for opt in step.options if opt.id == selected_id),
            step.options[0],
        )
        for p_key, p_val in option.patches.items():
            if p_key == "compliance_requirements":
                for std in p_val:
                    if std not in compliance_set:
                        compliance_set.append(std)
            elif p_key == "slot_overrides":
                for slot_key, comp_id in p_val.items():
                    slot_enum = ProductionSlot(slot_key)
                    if comp_id in valid_comp_ids and valid_comp_ids[comp_id].slot == slot_enum:
                        slot_overrides[slot_enum] = comp_id
            elif p_key == "mcp_connectors":
                mcp_connectors = list(p_val)
            elif p_key == "approval_gates":
                approval_gates = list(p_val)
            elif p_key == "action_risk_tier":
                action_risk_tier = str(p_val)
            elif p_key == "launch_gate_mode":
                launch_gate_mode = str(p_val)
            elif p_key == "hitl_policy":
                hitl_dict = dict(p_val)
            elif p_key == "eval_strategy":
                eval_dict = dict(p_val)
            else:
                scalar_patches[p_key] = p_val

    if merged_answers.get("domain") == "custom_workload":
        if custom_workload_name:
            scalar_patches["workload_name"] = custom_workload_name
        if custom_mcp_connectors:
            mcp_connectors = list(custom_mcp_connectors)
    elif custom_mcp_connectors:
        mcp_connectors = list(custom_mcp_connectors)

    if custom_compliance:
        for std in custom_compliance:
            if std not in compliance_set:
                compliance_set.append(std)

    primary_id = scalar_patches.get("primary_model_id", "anthropic/claude-sonnet-4.6")
    if primary_id not in models:
        primary_id = next(iter(models))
    worker_id = scalar_patches.get("worker_model_id", "anthropic/claude-haiku-4.5")
    if worker_id not in models:
        worker_id = primary_id

    hitl_policy = HitlPolicyConfig.model_validate(hitl_dict) if hitl_dict else HitlPolicyConfig()
    eval_strategy = (
        EvalStrategyConfig.model_validate(eval_dict)
        if eval_dict
        else EvalStrategyConfig(enable_llm_judge=True)
    )

    requirements = WorkloadRequirements(
        workload_name=str(scalar_patches.get("workload_name", "Enterprise AI Agent")),
        traffic=TrafficProfile(
            daily_requests=int(scalar_patches.get("daily_requests", 12_000)),
            peak_multiplier=float(scalar_patches.get("peak_multiplier", 3.0)),
            active_hours_per_day=float(scalar_patches.get("active_hours_per_day", 12.0)),
            working_days_per_month=int(scalar_patches.get("working_days_per_month", 30)),
        ),
        tokens=TokenProfile(
            avg_system_prompt_tokens=int(scalar_patches.get("avg_system_prompt_tokens", 1500)),
            avg_user_input_tokens=int(scalar_patches.get("avg_user_input_tokens", 700)),
            avg_output_tokens=int(scalar_patches.get("avg_output_tokens", 300)),
            tool_calls_per_request=int(scalar_patches.get("tool_calls_per_request", 2)),
            avg_tool_result_tokens=int(scalar_patches.get("avg_tool_result_tokens", 350)),
            cache_hit_rate=float(scalar_patches.get("cache_hit_rate", 0.75)),
        ),
        topology=TopologyConfig(
            pattern=ArchitecturePattern(
                scalar_patches.get("pattern", ArchitecturePattern.SUPERVISOR_WORKERS)
            ),
            primary_model_id=primary_id,
            worker_model_id=worker_id,
            num_workers=int(scalar_patches.get("num_workers", 2)),
            handoffs_per_request=int(scalar_patches.get("handoffs_per_request", 2)),
            parallel_workers=bool(scalar_patches.get("parallel_workers", True)),
            turns_per_request=int(scalar_patches.get("turns_per_request", 2)),
            supervisor_overhead_tokens=int(
                scalar_patches.get("supervisor_overhead_tokens", 250)
            ),
        ),
        max_latency_ms=float(scalar_patches.get("max_latency_ms", 15_000.0)),
        compliance_requirements=compliance_set,
        deployment_preference=DeploymentPreference(
            scalar_patches.get("deployment_preference", DeploymentPreference.VPC)
        ),
        data_residency=str(scalar_patches.get("data_residency", "US")),
        monthly_budget_usd=float(scalar_patches.get("monthly_budget_usd", 15_000.0)),
        cloud_provider=str(scalar_patches.get("cloud_provider", "AWS")),
        hitl_policy=hitl_policy,
        eval_strategy=eval_strategy,
    )

    return WizardResult(
        requirements=requirements,
        slot_overrides=slot_overrides,
        mcp_connectors=mcp_connectors,
        action_risk_tier=action_risk_tier,
        approval_gates=approval_gates,
        launch_gate_mode=launch_gate_mode,
    )


def preview_option_metrics(
    step_key: str,
    option_id: str,
    answers: dict[str, str],
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
    catalog: Optional[list[CatalogComponent]] = None,
    custom_workload_name: Optional[str] = None,
    custom_mcp_connectors: Optional[list[dict[str, Any]]] = None,
    custom_compliance: Optional[list[str]] = None,
) -> tuple[StackEvaluation, CalculatorResult]:
    """Compute live deterministic TCO & P95 latency preview for a candidate wizard option."""
    candidate_answers = dict(answers)
    candidate_answers[step_key] = option_id
    compiled = apply_wizard_answers(
        candidate_answers,
        pricing_catalog=pricing_catalog,
        catalog=catalog,
        custom_workload_name=custom_workload_name,
        custom_mcp_connectors=custom_mcp_connectors,
        custom_compliance=custom_compliance,
    )
    return evaluate_stack(
        compiled.requirements,
        selected_overrides=compiled.slot_overrides or None,
        catalog=catalog,
        pricing_catalog=pricing_catalog,
    )
