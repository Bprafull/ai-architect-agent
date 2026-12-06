"""Plain-English intake intent parser with offline keyword fallback and OpenRouter planning."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from core.discovery_wizard import WIZARD_STEPS, get_default_wizard_answers
from core.openrouter_client import (
    MIN_CRITIQUE_MAX_TOKENS,
    OpenRouterClient,
    OpenRouterConfigError,
    OpenRouterResponseError,
)

INTENT_SYSTEM_PROMPT = """You are a Principal AI Solutions Architect converting a plain-English goal into a DynamicDiscoveryPlan JSON.
Map prefilled_answers and recommended_overrides ONLY to the valid step keys and option IDs provided in the schema context.
Return strictly valid JSON matching DynamicDiscoveryPlan with keys:
- workload_name (string)
- summary (string)
- prefilled_answers (object of step_key -> option_id)
- recommended_overrides (object of step_key -> option_id)
- tailored_notes (object of step_key -> 1-line Architect Note tailored to the domain)
- custom_mcp_connectors (array of objects with keys Connector, Transport, Auth, pii_scrubbed)
- custom_compliance (array of strings from SOC2, GDPR, HIPAA, PCI-DSS, FEDRAMP, ZDR)
- detected_keywords (array of strings)"""


class DynamicDiscoveryPlan(BaseModel):
    """Structured pre-fill and tailored recommendations produced from plain-English intake."""

    workload_name: str
    summary: str
    prefilled_answers: dict[str, str] = Field(default_factory=dict)
    recommended_overrides: dict[str, str] = Field(default_factory=dict)
    tailored_notes: dict[str, str] = Field(default_factory=dict)
    custom_mcp_connectors: list[dict[str, Any]] = Field(default_factory=list)
    custom_compliance: list[str] = Field(default_factory=list)
    used_openrouter: bool = False
    detected_keywords: list[str] = Field(default_factory=list)


_VALID_STEP_OPTIONS: dict[str, set[str]] = {
    step.key: {opt.id for opt in step.options} for step in WIZARD_STEPS
}


def _sanitize_step_map(raw_map: dict[str, str]) -> dict[str, str]:
    return {
        key: val
        for key, val in raw_map.items()
        if key in _VALID_STEP_OPTIONS and val in _VALID_STEP_OPTIONS[key]
    }


def _extract_custom_connectors(text: str) -> list[dict[str, Any]]:
    connector_rules = [
        ("salesforce|crm", "mock_salesforce_crm", "MCP stdio"),
        ("zendesk|ticket", "mock_zendesk_tickets", "MCP stdio"),
        ("jira|github|pagerduty|devops", "mock_incident_jira_db", "VPC MCP"),
        ("ehr|fhir|epic|patient|clinical", "mock_ehr_fhir_read", "VPC PrivateLink"),
        ("erp|sap|netsuite|invoice|quote", "mock_erp_orders_db", "VPC MCP"),
        ("stripe|refund|payment|shopify|ecommerce", "mock_orders_refund_api", "Approval-gated MCP"),
        ("workday|hr|servicenow|itsm", "mock_workday_hr_itsm", "VPC MCP"),
        ("snowflake|databricks|unity|lakehouse|sql", "mock_lakehouse_sql", "VPC SQL/Vector"),
        ("slack|email|outreach|hubspot", "mock_outreach_sandbox", "Approval-gated MCP"),
    ]
    connectors: list[dict[str, Any]] = []
    for pattern, name, transport in connector_rules:
        if re.search(rf"\b(?:{pattern})\b", text):
            connectors.append(
                {
                    "Connector": name,
                    "Transport": transport,
                    "Auth": "Mock fixture",
                    "pii_scrubbed": True,
                }
            )
    return connectors[:3]


def parse_plain_english_intent(prompt: str) -> DynamicDiscoveryPlan:
    """Deterministically parse plain-English intake into pre-filled MCQs and tailored notes."""
    text = prompt.strip().lower()
    answers = get_default_wizard_answers()
    recommended: dict[str, str] = {}
    notes: dict[str, str] = {}
    keywords: list[str] = []
    compliance: list[str] = []

    # 1. Domain detection across 10 enterprise use cases + Custom
    domain_rules: list[tuple[str, str, str]] = [
        (r"\b(?:hipaa|clinical|patient|ehr|fhir|medical|health)\b", "hipaa_intake", "HIPAA Clinical Intake Agent"),
        (r"\b(?:legal|contract|nda|redline|clause|counsel)\b", "legal_contract", "Legal Contract Review"),
        (r"\b(?:financial|equity|sec|10-k|earnings|investment|portfolio)\b", "financial_research", "Financial Research Analyst"),
        (r"\b(?:quote-to-cash|q2c|erp|invoice|billing|purchase order)\b", "quote_to_cash", "Quote-to-Cash ERP"),
        (r"\b(?:refund|ecommerce|e-commerce|return|shopify|order concierge)\b", "ecommerce_refund", "E-Commerce Refund Concierge"),
        (r"\b(?:sdr|sales|outreach|prospect|lead gen|pipeline)\b", "sales_sdr", "Enterprise Sales SDR"),
        (r"\b(?:hr|onboarding|service desk|servicenow|itsm|employee)\b", "hr_it_desk", "HR & IT Service Desk"),
        (r"\b(?:supply chain|inventory|logistics|warehouse|procurement)\b", "supply_chain", "Supply Chain Planning Agent"),
        (r"\b(?:incident|devops|sre|runbook|ci/cd|pagerduty|kubernetes logs)\b", "devops_copilot", "Engineering & Incident Ops"),
        (r"\b(?:support|copilot|zendesk|helpdesk|customer service)\b", "support_copilot", "Enterprise Support Copilot"),
    ]
    matched_domain = "custom_workload"
    workload_name = "Custom Enterprise AI Agent"
    for pattern, domain_id, label in domain_rules:
        match = re.search(pattern, text)
        if match:
            matched_domain = domain_id
            workload_name = label
            keywords.append(match.group(0))
            break

    if matched_domain == "custom_workload" and prompt.strip():
        short_title = " ".join(prompt.strip().split()[:6]).rstrip(".,;:")
        workload_name = f"{short_title[:42]} Agent"

    answers["domain"] = matched_domain
    recommended["domain"] = matched_domain
    notes["domain"] = f"Pre-selected '{workload_name}' from your plain-English intake."

    # 2. Cloud & Managed Services detection
    if re.search(r"\b(?:bedrock|agentcore)\b", text):
        answers["cloud_deployment"] = "aws_bedrock_agentcore"
        recommended["cloud_deployment"] = "aws_bedrock_agentcore"
        notes["cloud_deployment"] = "Matched AWS Bedrock AgentCore Runtime V2 from prompt."
        keywords.append("aws_bedrock")
    elif re.search(r"\b(?:aws|fargate|ecs)\b", text):
        answers["cloud_deployment"] = "aws_ecs_fargate"
        recommended["cloud_deployment"] = "aws_ecs_fargate"
        notes["cloud_deployment"] = "Matched AWS ECS Fargate Private VPC from prompt."
        keywords.append("aws")
    elif re.search(r"\b(?:azure|foundry|entra)\b", text):
        answers["cloud_deployment"] = "azure_foundry"
        recommended["cloud_deployment"] = "azure_foundry"
        notes["cloud_deployment"] = "Matched Microsoft Azure Foundry Agent Service from prompt."
        keywords.append("azure")
    elif re.search(r"\b(?:gcp|google cloud|vertex|cloud run)\b", text):
        answers["cloud_deployment"] = "gcp_vertex"
        recommended["cloud_deployment"] = "gcp_vertex"
        notes["cloud_deployment"] = "Matched GCP Vertex AI Agent Engine from prompt."
        keywords.append("gcp")
    elif re.search(r"\b(?:databricks|mosaic|unity catalog)\b", text):
        answers["cloud_deployment"] = "databricks_mosaic"
        recommended["cloud_deployment"] = "databricks_mosaic"
        notes["cloud_deployment"] = "Matched Databricks Mosaic AI + Unity Catalog from prompt."
        keywords.append("databricks")
    elif re.search(r"\b(?:on-prem|on prem|air-gap|airgap|self-hosted|kubernetes|k8s)\b", text):
        answers["cloud_deployment"] = "on_prem_k8s"
        answers["security"] = "on_prem_airgapped"
        answers["model_strategy"] = "sovereign_llama"
        recommended["cloud_deployment"] = "on_prem_k8s"
        recommended["security"] = "on_prem_airgapped"
        recommended["model_strategy"] = "sovereign_llama"
        notes["cloud_deployment"] = "On-Premises Kubernetes selected with air-gapped sovereignty."
        keywords.append("on_prem")

    # 3. Compliance & Residency detection
    if "hipaa" in text:
        compliance.extend(["HIPAA", "SOC2", "ZDR"])
        if answers["security"] != "on_prem_airgapped":
            answers["security"] = "vpc_us"
            recommended["security"] = "vpc_us"
        notes["security"] = "HIPAA detected: Private VPC isolation enforces PHI boundaries."
        keywords.append("hipaa")
    if re.search(r"\b(?:pci|pci-dss|card|payment|refund|billing)\b", text):
        compliance.append("PCI-DSS")
        keywords.append("pci")
    if re.search(r"\b(?:eu|europe|gdpr|germany|france)\b", text):
        compliance.extend(["SOC2", "GDPR"])
        if answers["security"] != "on_prem_airgapped":
            answers["security"] = "vpc_eu"
            recommended["security"] = "vpc_eu"
            notes["security"] = "EU/GDPR detected: Private VPC (EU Residency) pre-selected."
        keywords.append("eu_gdpr")
    if "fedramp" in text:
        compliance.append("FEDRAMP")
        keywords.append("fedramp")

    # 4. Volume detection
    if re.search(r"\b(?:100k|1m|2m|3m|million|high scale|high-scale)\b", text):
        answers["volume"] = "high_scale_3m"
        answers["knowledge_base"] = "scale_qdrant"
        answers["budget_launch"] = "enterprise_40k"
        recommended["volume"] = "high_scale_3m"
        recommended["knowledge_base"] = "scale_qdrant"
        notes["volume"] = "High-scale volume detected (~3M/mo); Qdrant recommended for >15 RPS."
        keywords.append("high_scale")
    elif re.search(r"\b(?:25k|50k|750k|enterprise)\b", text):
        answers["volume"] = "enterprise_750k"
        recommended["volume"] = "enterprise_750k"
        keywords.append("enterprise_volume")
    elif re.search(r"\b(?:pilot|poc|beta|small|1k)\b", text):
        answers["volume"] = "pilot_30k"
        recommended["volume"] = "pilot_30k"
        keywords.append("pilot")

    # 5. Latency SLA & Topology detection
    if re.search(r"\b(?:sub-2s|sub 2s|<2s|realtime|real-time|voice|low latency)\b", text):
        answers["latency_sla"] = "realtime_2s"
        answers["topology"] = "single_agent"
        answers["model_strategy"] = "speed_flash"
        recommended["latency_sla"] = "realtime_2s"
        recommended["topology"] = "single_agent"
        recommended["model_strategy"] = "speed_flash"
        notes["topology"] = "Real-time <2.0s SLA detected: Single Agent + Gemini Flash minimizes TTFT."
        keywords.append("realtime")
    elif re.search(r"\b(?:multi-agent|multi agent|supervisor|workers|parallel)\b", text):
        answers["topology"] = "sup_workers_2"
        recommended["topology"] = "sup_workers_2"
        keywords.append("multi_agent")

    # 6. HITL Policy detection
    if re.search(r"\b(?:full hitl|every action|100% human|manual sign-off)\b", text):
        answers["hitl_policy"] = "full_hitl"
        recommended["hitl_policy"] = "full_hitl"
        notes["hitl_policy"] = "Full HITL approval policy pre-selected with 15-min timeout SLA."
        keywords.append("full_hitl")
    elif re.search(r"\b(?:refund|wire|write|approval|hitl|human|escalate|erp|commit)\b", text):
        answers["hitl_policy"] = "hybrid_risk_gated"
        recommended["hitl_policy"] = "hybrid_risk_gated"
        notes["hitl_policy"] = "Hybrid Risk-Gated HITL + HOTL escalates >$500 & irreversible writes."
        keywords.append("hitl_risk_gated")
    elif re.search(r"\b(?:autonomous|hotl|hootl|unattended|batch)\b", text):
        answers["hitl_policy"] = "autonomous_hotl"
        recommended["hitl_policy"] = "autonomous_hotl"
        notes["hitl_policy"] = "Autonomous HOTL/HOOTL with async >$5,000 exception monitoring."
        keywords.append("autonomous_hotl")

    # 7. Evals & LLM-as-a-Judge detection
    if "mlflow" in text or answers["cloud_deployment"] == "databricks_mosaic":
        answers["eval_strategy"] = "databricks_mlflow"
        recommended["eval_strategy"] = "databricks_mlflow"
    elif re.search(r"\b(?:deepeval|g-eval|geval|trajectory)\b", text):
        answers["eval_strategy"] = "deepeval_geval"
        recommended["eval_strategy"] = "deepeval_geval"
    elif re.search(r"\b(?:arize|phoenix)\b", text):
        answers["eval_strategy"] = "arize_phoenix"
        recommended["eval_strategy"] = "arize_phoenix"

    custom_connectors = _extract_custom_connectors(text)
    summary = (
        f"Parsed '{workload_name}' on {answers['cloud_deployment']} "
        f"({answers['security']}, {answers['hitl_policy']}, {answers['eval_strategy']})."
    )
    return DynamicDiscoveryPlan(
        workload_name=workload_name,
        summary=summary,
        prefilled_answers=answers,
        recommended_overrides=recommended,
        tailored_notes=notes,
        custom_mcp_connectors=custom_connectors,
        custom_compliance=list(dict.fromkeys(compliance)),
        used_openrouter=False,
        detected_keywords=list(dict.fromkeys(keywords)),
    )


def generate_dynamic_discovery_plan(
    prompt: str,
    api_key: Optional[str] = None,
    client: Optional[OpenRouterClient] = None,
) -> DynamicDiscoveryPlan:
    """Parse plain-English intent using OpenRouter when configured, else offline keywords."""
    baseline = parse_plain_english_intent(prompt)

    if client is None and not (api_key and api_key.strip()):
        return baseline

    step_schema = {
        step.key: [opt.id for opt in step.options] for step in WIZARD_STEPS
    }
    user_payload = json.dumps(
        {
            "user_prompt": prompt,
            "valid_step_options": step_schema,
            "baseline_keywords": baseline.detected_keywords,
        },
        indent=2,
    )

    owns_client = client is None
    active_client = client or OpenRouterClient(api_key=api_key.strip())  # type: ignore[union-attr]
    try:
        llm_plan = active_client.complete_structured(
            system_prompt=INTENT_SYSTEM_PROMPT,
            user_prompt=user_payload,
            response_model=DynamicDiscoveryPlan,
            task_type="critique",
            max_tokens=MIN_CRITIQUE_MAX_TOKENS,
        )
        merged_answers = dict(baseline.prefilled_answers)
        merged_answers.update(_sanitize_step_map(llm_plan.prefilled_answers))
        merged_recs = dict(baseline.recommended_overrides)
        merged_recs.update(_sanitize_step_map(llm_plan.recommended_overrides))
        merged_notes = dict(baseline.tailored_notes)
        merged_notes.update(
            {k: v for k, v in llm_plan.tailored_notes.items() if k in _VALID_STEP_OPTIONS and v}
        )
        return DynamicDiscoveryPlan(
            workload_name=llm_plan.workload_name.strip() or baseline.workload_name,
            summary=llm_plan.summary.strip() or baseline.summary,
            prefilled_answers=merged_answers,
            recommended_overrides=merged_recs,
            tailored_notes=merged_notes,
            custom_mcp_connectors=llm_plan.custom_mcp_connectors or baseline.custom_mcp_connectors,
            custom_compliance=llm_plan.custom_compliance or baseline.custom_compliance,
            used_openrouter=True,
            detected_keywords=llm_plan.detected_keywords or baseline.detected_keywords,
        )
    except (OpenRouterConfigError, OpenRouterResponseError):
        return baseline
    finally:
        if owns_client:
            active_client.close()
