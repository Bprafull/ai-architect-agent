"""Screen 3: Blueprint Export (.md) and Starter Prototype (.zip) builder view."""

from __future__ import annotations

import os
import re
from typing import Any, Optional

from agents.prototype_builder import (
    PrototypeBundle,
    build_blueprint_markdown,
    build_prototype_zip,
)
from core.calculator import load_pricing_catalog
from core.openrouter_client import OpenRouterClient
from core.schemas import (
    BadgeSeverity,
    CatalogComponent,
    ModelPricing,
    ProductionSlot,
    SupervisorRunResult,
    WorkloadRequirements,
)
from core.stack_engine import REQUIRED_SLOTS, evaluate_stack, load_catalog
from ui.screen_stack_builder import PlateEvaluation, evaluate_plate_state
from ui.screen_workbench import build_default_requirements


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "ai_architect_agent"


def resolve_export_plate(
    session_state: Any,
    requirements: WorkloadRequirements,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> dict[ProductionSlot, Optional[str]]:
    """Resolve the active 6-slot plate from shared st.session_state."""
    stack_plate = session_state.get("stack_plate")
    if isinstance(stack_plate, dict) and stack_plate:
        return {slot: stack_plate.get(slot) for slot in REQUIRED_SLOTS}

    slot_overrides = session_state.get("slot_overrides") or {}
    if len(slot_overrides) == len(REQUIRED_SLOTS):
        return {slot: slot_overrides[slot] for slot in REQUIRED_SLOTS}

    auto_eval, _ = evaluate_stack(
        requirements,
        selected_overrides=slot_overrides or None,
        catalog=catalog,
        pricing_catalog=pricing_catalog,
    )
    return {slot: rec.selected.id for slot, rec in auto_eval.slots.items()}


def prepare_export_payload(
    session_state: Any,
    use_openrouter: bool = False,
    openrouter_api_key: Optional[str] = None,
    client: Optional[OpenRouterClient] = None,
    catalog: Optional[list[CatalogComponent]] = None,
    pricing_catalog: Optional[dict[str, ModelPricing]] = None,
) -> tuple[PlateEvaluation, str, PrototypeBundle]:
    """Deterministically prepare readiness gate, Markdown blueprint, and starter ZIP."""
    components = catalog if catalog is not None else load_catalog()
    models = pricing_catalog if pricing_catalog is not None else load_pricing_catalog()

    requirements: WorkloadRequirements = session_state.get(
        "requirements"
    ) or build_default_requirements(models)
    slot_overrides: Optional[dict[ProductionSlot, str]] = session_state.get("slot_overrides")
    supervisor_result: Optional[SupervisorRunResult] = session_state.get("supervisor_result")

    plate = resolve_export_plate(
        session_state,
        requirements,
        catalog=components,
        pricing_catalog=models,
    )
    plate_eval = evaluate_plate_state(
        plate,
        requirements,
        catalog=components,
        pricing_catalog=models,
    )
    session_state["plate_validation"] = plate_eval

    blueprint_md = build_blueprint_markdown(
        requirements=requirements,
        stack_plate=plate,
        slot_overrides=slot_overrides,
        plate_validation=plate_eval,
        supervisor_result=supervisor_result,
        catalog=components,
        pricing_catalog=models,
    )

    effective_key = openrouter_api_key if use_openrouter else None
    bundle = build_prototype_zip(
        requirements=requirements,
        stack_plate=plate,
        slot_overrides=slot_overrides,
        plate_validation=plate_eval,
        openrouter_api_key=effective_key,
        client=client,
        catalog=components,
        pricing_catalog=models,
    )
    return plate_eval, blueprint_md, bundle


def render_export() -> None:
    """Render Screen 3: Blueprint Export & Starter Prototype Builder."""
    import streamlit as st

    pricing_catalog = load_pricing_catalog()
    catalog = load_catalog()
    if "requirements" not in st.session_state:
        st.session_state.requirements = build_default_requirements(pricing_catalog)

    requirements: WorkloadRequirements = st.session_state.requirements
    slug = _slugify(requirements.workload_name)

    st.title(f"Blueprint Export & Starter Prototype — {requirements.workload_name}")

    st.warning(
        "Pricing and catalog data are static snapshots (see as-of dates in knowledge/*.json). "
        "Verify live vendor pricing and compliance rules before relying on this blueprint. "
        "The starter ZIP uses offline mock connectors only."
    )

    api_key = st.session_state.get("openrouter_api_key", os.getenv("OPENROUTER_API_KEY", ""))
    customize_with_llm = st.session_state.get("export_use_openrouter", False)

    plate_eval, blueprint_md, bundle = prepare_export_payload(
        st.session_state,
        use_openrouter=bool(customize_with_llm and api_key.strip()),
        openrouter_api_key=api_key,
        catalog=catalog,
        pricing_catalog=pricing_catalog,
    )

    sandbox_override = False
    warning_badges = [b for b in plate_eval.badges if b.severity == BadgeSeverity.WARNING]
    if not plate_eval.prod_ready:
        st.error(
            f"{plate_eval.status_label} ({plate_eval.populated_slots}/6 slots) — "
            "Export is blocked until violations are resolved or Sandbox Override is enabled."
        )
        for reason in plate_eval.block_reasons:
            st.caption(f"- {reason}")
        sandbox_override = st.checkbox(
            "Sandbox Override (Allow export for non-production prototyping)",
            value=False,
            key="export_sandbox_override",
        )
    elif warning_badges:
        st.warning(
            f"Prod Ready (with Warnings) ({plate_eval.populated_slots}/6 slots) — "
            "Review active warning(s) below before production cutover."
        )
        seen_warn: set[str] = set()
        for badge in warning_badges:
            msg = f"{badge.badge_type.value}: {badge.reason}"
            if msg not in seen_warn:
                seen_warn.add(msg)
                st.caption(f"- {msg}")
    else:
        st.success(
            f"{plate_eval.status_label} ({plate_eval.populated_slots}/6 slots) — "
            "All compliance, scale, latency, and budget gates passed."
        )

    export_allowed = plate_eval.prod_ready or sandbox_override

    col_md, col_zip = st.columns([1.35, 1.0], gap="medium")

    with col_md:
        st.subheader("Executive Architecture Blueprint (.md)")
        st.download_button(
            "Download Blueprint (.md)",
            data=blueprint_md,
            file_name=f"{slug}_blueprint.md",
            mime="text/markdown",
            disabled=not export_allowed,
            use_container_width=True,
            key="download_blueprint_md",
        )
        with st.container(height=540, border=True):
            st.markdown(blueprint_md)

    with col_zip:
        st.subheader("Starter Prototype Repository (.zip)")
        with st.container(border=True):
            use_llm_toggle = st.checkbox(
                "Customize domain prompt & test cases via OpenRouter",
                value=bool(customize_with_llm),
                key="export_use_openrouter",
            )
            if use_llm_toggle and not api_key.strip():
                st.caption("Add OPENROUTER_API_KEY in the sidebar expander to enable customization; using deterministic defaults.")

        st.download_button(
            "Build & Download Starter Repo (.zip)",
            data=bundle.zip_bytes,
            file_name=f"{slug}_{bundle.template_dir}.zip",
            mime="application/zip",
            disabled=not export_allowed,
            type="primary",
            use_container_width=True,
            key="download_starter_zip",
        )
        st.caption(
            f"Template: `{bundle.template_dir}` | "
            f"Mode: {'OpenRouter-customized' if bundle.used_openrouter else 'Deterministic offline defaults'}"
        )
        if bundle.fallback_reason:
            st.warning(f"OpenRouter customization fell back to defaults: {bundle.fallback_reason}")

        file_paths = sorted(bundle.files.keys())
        with st.container(border=True):
            st.markdown("**Generated Starter File Tree**")
            st.code("\n".join(f"├── {path}" for path in file_paths), language="text")

        selected_file = st.selectbox(
            "Preview Generated File",
            options=file_paths,
            key="export_preview_file",
        )
        if selected_file:
            lang = "python" if selected_file.endswith(".py") else "markdown"
            st.code(bundle.files[selected_file], language=lang)
