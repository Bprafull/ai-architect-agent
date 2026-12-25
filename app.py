"""Streamlit wide-mode entrypoint with global theme, shared state, and 3-screen nav."""

from __future__ import annotations

import os

import streamlit as st

from core.calculator import load_pricing_catalog
from core.discovery_wizard import apply_wizard_answers, get_default_wizard_answers
from core.schemas import ArchitecturePattern, WorkloadRequirements
from ui.screen_export import render_export
from ui.screen_stack_builder import render_stack_builder
from ui.screen_workbench import render_workbench

NAV_OPTIONS = ["Architect Workbench", "Stack Builder", "Blueprint Export"]

GLOBAL_THEME_CSS = """
<style>
.block-container {
    padding-top: 3.2rem !important;
    padding-bottom: 1.5rem !important;
    max-width: 100% !important;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #1E293B !important;
    border-radius: 10px !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.38rem !important;
    line-height: 1.2 !important;
}
.arch-header-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.45rem 0.85rem;
    margin-bottom: 0.55rem;
    border: 1px solid #1E293B;
    border-radius: 10px;
    background: linear-gradient(90deg, rgba(30,41,59,0.78), rgba(15,23,42,0.94));
}
.arch-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    margin: 2px 4px 2px 0;
    border: 1px solid transparent;
}
.arch-badge--selected {
    background: rgba(79, 70, 229, 0.24);
    color: #C7D2FE;
    border-color: #6366F1;
}
.arch-badge--ready {
    background: rgba(16, 185, 129, 0.18);
    color: #A7F3D0;
    border-color: #10B981;
}
.arch-badge--warn {
    background: rgba(245, 158, 11, 0.18);
    color: #FDE68A;
    border-color: #F59E0B;
}
.arch-badge--block {
    background: rgba(239, 68, 68, 0.20);
    color: #FECACA;
    border-color: #EF4444;
}
.arch-text-card-title {
    font-size: 0.78rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.2rem;
}
.arch-text-card-value {
    font-size: 1.02rem;
    font-weight: 600;
    color: #F8FAFC;
    line-height: 1.3;
    word-break: break-word;
}
.arch-stack-wrap {
    display: flex;
    flex-direction: column;
    gap: 4px;
    margin: 0.25rem 0 0.65rem 0;
}
.arch-layer {
    border-radius: 10px;
    padding: 0.60rem 0.85rem;
    border: 1px solid #1E293B;
    border-left-width: 5px;
    background: rgba(15, 23, 42, 0.88);
}
.arch-layer--blue { border-left-color: #3B82F6; background: rgba(30, 58, 138, 0.16); }
.arch-layer--amber { border-left-color: #F59E0B; background: rgba(120, 53, 15, 0.16); }
.arch-layer--indigo { border-left-color: #6366F1; background: rgba(49, 46, 129, 0.20); }
.arch-layer--teal { border-left-color: #14B8A6; background: rgba(19, 78, 74, 0.18); }
.arch-layer--purple { border-left-color: #8B5CF6; background: rgba(76, 29, 149, 0.16); }
.arch-layer-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 0.32rem;
}
.arch-layer-title {
    font-size: 0.84rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: 0.02em;
}
.arch-layer-metrics {
    font-size: 0.74rem;
    font-weight: 600;
    color: #CBD5E1;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid #334155;
    border-radius: 999px;
    padding: 2px 9px;
    white-space: nowrap;
}
.arch-layer-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.arch-pill {
    font-size: 0.76rem;
    color: #E2E8F0;
    background: rgba(30, 41, 59, 0.9);
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 2px 8px;
}
.arch-flow-arrow {
    text-align: center;
    color: #64748B;
    font-size: 0.88rem;
    font-weight: 700;
    line-height: 1;
}
.arch-note-box {
    padding: 0.45rem 0.70rem;
    border-radius: 8px;
    border: 1px solid #334155;
    background: rgba(30, 41, 59, 0.55);
    font-size: 0.84rem;
    color: #E2E8F0;
    margin: 0.35rem 0;
}
</style>
"""


def _ensure_shared_state() -> None:
    """Initialize shared Pydantic state in st.session_state across all 3 screens."""
    if "wizard_answers" not in st.session_state:
        st.session_state.wizard_answers = get_default_wizard_answers()
    if "wizard_step_idx" not in st.session_state:
        st.session_state.wizard_step_idx = 0
    if "requirements" not in st.session_state:
        pricing_catalog = load_pricing_catalog()
        compiled = apply_wizard_answers(
            st.session_state.wizard_answers,
            pricing_catalog=pricing_catalog,
        )
        st.session_state.requirements = compiled.requirements
        st.session_state.slot_overrides = compiled.slot_overrides
        st.session_state.mcp_connectors = compiled.mcp_connectors
        st.session_state.wizard_result = compiled
        st.session_state.goal_prompt = ""
    if "slot_overrides" not in st.session_state:
        st.session_state.slot_overrides = {}
    if "openrouter_api_key" not in st.session_state:
        st.session_state.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "")


def _render_shared_api_key_sidebar() -> None:
    """Render a single shared OpenRouter API Key expander in the sidebar."""
    with st.sidebar:
        with st.expander("OpenRouter API Key", expanded=False):
            key_val = st.text_input(
                "OPENROUTER_API_KEY",
                value=st.session_state.get("openrouter_api_key", ""),
                type="password",
                help="Shared across Workbench, Stack Builder, and Blueprint Export.",
                key="shared_openrouter_api_key_input",
            )
            st.session_state.openrouter_api_key = key_val
            if key_val.strip():
                st.caption("OpenRouter key configured for live critiques & synthesis.")
            else:
                st.caption("Optional: offline deterministic mode active without a key.")


def _render_active_constraints_sidebar(requirements: WorkloadRequirements) -> None:
    """Render a compact read-only Active Constraints summary on Stack Builder & Export."""
    topo = requirements.topology
    topo_label = (
        "Single Agent"
        if topo.pattern == ArchitecturePattern.SINGLE_AGENT
        else f"Supervisor + Workers ({topo.handoffs_per_request})"
    )
    primary_short = topo.primary_model_id.split("/", 1)[-1]
    worker_short = (
        (topo.worker_model_id or topo.primary_model_id).split("/", 1)[-1]
        if topo.pattern == ArchitecturePattern.SUPERVISOR_WORKERS
        else "-"
    )
    budget_str = (
        f"${requirements.monthly_budget_usd:,.0f}/mo"
        if requirements.monthly_budget_usd is not None
        else "Uncapped"
    )
    sla_str = (
        f"{requirements.max_latency_ms / 1000.0:.1f}s"
        if requirements.max_latency_ms >= 1000
        else f"{requirements.max_latency_ms:,.0f}ms"
    )
    compliance_str = ", ".join(requirements.compliance_requirements) or "None"

    with st.sidebar:
        with st.container(border=True):
            st.markdown("**Active Constraints**")
            st.caption(f"**Workload:** {requirements.workload_name}")
            st.caption(f"**Cloud:** {requirements.cloud_provider} | **Isolation:** {requirements.deployment_preference.value} ({requirements.data_residency})")
            st.caption(f"**Topology:** {topo_label}")
            st.caption(f"**Primary:** `{primary_short}`")
            if worker_short != "-":
                st.caption(f"**Worker:** `{worker_short}`")
            st.caption(f"**HITL:** `{requirements.hitl_policy.mode.value}` ({requirements.hitl_policy.approval_timeout_minutes}m SLA)")
            st.caption(
                f"**Evals:** {int(requirements.eval_strategy.online_sample_rate * 100)}% sample | "
                f"{requirements.eval_strategy.golden_set_size} golden"
            )
            st.caption(f"**Budget Cap:** {budget_str} | **SLA:** {sla_str}")
            st.caption(f"**Compliance:** {compliance_str}")


def _render_how_to_use_guide() -> None:
    """Render a clean 5-step plain-English walkthrough in the top header area."""
    with st.expander("? How to Use", expanded=False):
        st.markdown(
            "1. **Describe Your Goal (Screen 1):** Type what you want to build in plain terms and click "
            "**Generate Tailored Questions** to auto-fill domain, cloud, compliance, HITL, and volume.\n"
            "2. **Refine via Guided Discovery (Screen 1):** Step through the 12-question MCQ grid to lock "
            "cloud managed services, HITL triggers, LLM-as-a-Judge sampling, and budget while watching the 5-layer diagram update live.\n"
            "3. **Customize Components (Screen 2 — Stack Builder):** Click **Jump to Stack Builder** to swap "
            "any of the 6 production slots, inspect `+$X/mo` deltas and compatibility badges, and click **Validate & Update**.\n"
            "4. **Review & Stress-Test (Screens 1 & 2):** Run **Critique My Plate** or **Run Architect** (with an optional OpenRouter key in the sidebar) to check the deterministic Verification Gate.\n"
            "5. **Export Blueprint & Starter Repo (Screen 3 — Blueprint Export):** Download the 8-section Architecture "
            "Blueprint (`.md`) and the runnable Python starter repo (`.zip`) with working PII redaction and safe offline mock connectors."
        )


SCOPING_DISCLAIMER = 'Scoping tool: deterministic FinOps/architecture estimates from static, date-stamped pricing and catalog data, plus optional one-shot LLM critiques and a mock-only starter kit. Not a deployed agent platform, not real MCP execution, and not a security or compliance certification. Verify live vendor pricing and compliance rules before use.'


def main() -> None:
    """Configure wide-mode layout, theme CSS, shared state, and top navigation."""
    st.set_page_config(
        page_title="AI Architect Agent",
        page_icon=":building_construction:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(GLOBAL_THEME_CSS, unsafe_allow_html=True)
    _ensure_shared_state()
    _render_shared_api_key_sidebar()

    if "_pending_screen" in st.session_state:
        st.session_state.active_screen = st.session_state.pop("_pending_screen")

    st.markdown(
        '<div class="arch-header-bar">'
        '<span><strong>AI Architect Agent</strong> &nbsp;|&nbsp; Deterministic Architecture Scoping & Mock Starter Kits</span>'
        '<span class="arch-badge arch-badge--selected">OpenRouter + Pydantic v2</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(SCOPING_DISCLAIMER)

    nav_col, guide_col = st.columns([3.0, 1.3], gap="small")
    with nav_col:
        active_screen = st.radio(
            "Workspace View",
            options=NAV_OPTIONS,
            horizontal=True,
            label_visibility="collapsed",
            key="active_screen",
        )
    with guide_col:
        _render_how_to_use_guide()

    if active_screen in ("Stack Builder", "Blueprint Export"):
        _render_active_constraints_sidebar(st.session_state.requirements)

    if active_screen == "Stack Builder":
        render_stack_builder()
    elif active_screen == "Blueprint Export":
        render_export()
    else:
        render_workbench()


if __name__ == "__main__":
    main()
