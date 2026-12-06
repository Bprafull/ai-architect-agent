"""Mocked unit tests for Stack Builder, plate readiness gate, and app.py navigation."""

from __future__ import annotations

import json
import sys
import types
from typing import Any

import httpx

import app
from core.openrouter_client import OpenRouterClient
from core.schemas import (
    ArchitecturePattern,
    BadgeType,
    DeploymentPreference,
    ProductionSlot,
    TrafficProfile,
)
from core.stack_engine import REQUIRED_SLOTS
from ui.screen_stack_builder import (
    PlateCritiqueOutput,
    apply_topology_switch,
    build_component_cards,
    build_plate_for_preset,
    build_worker_trays,
    critique_plate_via_openrouter,
    evaluate_plate_state,
    filter_component_cards,
    validate_and_update_session_state,
)
from ui.screen_workbench import build_default_requirements


class _SessionState(dict):
    """Attribute-accessible dict mimicking st.session_state."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class _FakeStreamlit:
    """Lightweight mocked Streamlit surface (no AppTest or server required)."""

    def __init__(self, active_screen: str = "Stack Builder", click_button: str | None = None) -> None:
        self.session_state = _SessionState()
        self.active_screen = active_screen
        self.click_button = click_button
        self.page_configs: list[dict[str, Any]] = []
        self.columns_specs: list[Any] = []
        self.tabs_calls: list[list[str]] = []
        self.buttons_seen: list[str] = []
        self.metrics: list[dict[str, Any]] = []
        self.successes: list[str] = []
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.sidebar = self

    def __enter__(self) -> "_FakeStreamlit":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **kw: None

    def set_page_config(self, **kwargs: Any) -> None:
        self.page_configs.append(kwargs)

    def container(self, *args: Any, **kwargs: Any) -> "_FakeStreamlit":
        return self

    def expander(self, *args: Any, **kwargs: Any) -> "_FakeStreamlit":
        return self

    def spinner(self, *args: Any, **kwargs: Any) -> "_FakeStreamlit":
        return self

    def columns(self, spec: Any, **kwargs: Any) -> list["_FakeStreamlit"]:
        self.columns_specs.append(spec)
        count = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
        return [self for _ in range(count)]

    def tabs(self, names: list[str]) -> list["_FakeStreamlit"]:
        self.tabs_calls.append(list(names))
        return [self for _ in names]

    def radio(self, label: str, options: list[Any], index: int = 0, **kwargs: Any) -> Any:
        if label == "Workspace View":
            return self.active_screen
        return options[index]

    def selectbox(self, label: str, options: list[Any], index: int = 0, **kwargs: Any) -> Any:
        return options[index]

    def checkbox(self, label: str, value: bool = False, **kwargs: Any) -> bool:
        return value

    def text_input(self, label: str, value: str = "", **kwargs: Any) -> str:
        return value

    def button(self, label: str, **kwargs: Any) -> bool:
        self.buttons_seen.append(label)
        return self.click_button == label

    def metric(self, label: str, value: Any, delta: Any = None, **kwargs: Any) -> None:
        self.metrics.append({"label": label, "value": value, "delta": delta})

    def success(self, msg: str) -> None:
        self.successes.append(msg)

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def rerun(self) -> None:
        return None


def test_preset_option_a_vs_start_empty() -> None:
    req = build_default_requirements()
    option_a_plate = build_plate_for_preset("option_a", req)
    empty_plate = build_plate_for_preset("empty", req)

    assert set(option_a_plate.keys()) == set(REQUIRED_SLOTS)
    assert all(comp_id is not None for comp_id in option_a_plate.values())
    assert set(empty_plate.keys()) == set(REQUIRED_SLOTS)
    assert all(comp_id is None for comp_id in empty_plate.values())


def test_topology_switch_single_agent_vs_supervisor_workers() -> None:
    req = build_default_requirements()
    single = apply_topology_switch(req, ArchitecturePattern.SINGLE_AGENT)
    assert single.topology.pattern == ArchitecturePattern.SINGLE_AGENT

    multi = apply_topology_switch(
        single.model_copy(
            update={"topology": single.topology.model_copy(update={"worker_model_id": None})}
        ),
        ArchitecturePattern.SUPERVISOR_WORKERS,
    )
    assert multi.topology.pattern == ArchitecturePattern.SUPERVISOR_WORKERS
    assert multi.topology.worker_model_id is not None


def test_component_cards_cost_deltas_badges_and_filtering() -> None:
    req = build_default_requirements().model_copy(
        update={
            "deployment_preference": DeploymentPreference.VPC,
            "compliance_requirements": ["HIPAA"],
            "traffic": TrafficProfile(
                daily_requests=720_000,  # 50 peak RPS -> exceeds sqlite_fts_local (15 RPS)
                peak_multiplier=3.0,
                active_hours_per_day=12.0,
            ),
            "max_latency_ms": 2000.0,
        }
    )
    empty_plate = build_plate_for_preset("empty", req)
    cards = build_component_cards(req, empty_plate)
    by_id = {c.component.id: c for c in cards}

    # Empty plate -> adding pgvector shows positive +$X/mo delta.
    assert by_id["pgvector_postgres"].cost_delta_usd > 0
    assert by_id["pgvector_postgres"].cost_delta_label.startswith("+$")

    # Compatibility badges present on incompatible components.
    assert BadgeType.COMPLIANCE_BLOCK in by_id["direct_openrouter_saas"].badge_types
    assert by_id["direct_openrouter_saas"].is_blocked is True
    assert by_id["pgvector_postgres"].is_blocked is False
    assert BadgeType.SCALE_MISMATCH in by_id["sqlite_fts_local"].badge_types
    assert BadgeType.LATENCY_RISK in by_id["nemo_guardrails_vpc"].badge_types
    # Low-overhead cards (<= 25ms) are not stamped with Latency Risk when LLM drives overrun.
    assert BadgeType.LATENCY_RISK not in by_id["otel_grafana_vpc"].badge_types
    assert BadgeType.LATENCY_RISK not in by_id["python_threadpool_runtime"].badge_types

    # Replacing a costly selected slot with a cheaper component yields negative delta.
    filled_plate = dict(empty_plate)
    filled_plate[ProductionSlot.MEMORY_RETRIEVAL] = "qdrant_cluster"
    swap_cards = {c.component.id: c for c in build_component_cards(req, filled_plate)}
    assert swap_cards["pgvector_postgres"].cost_delta_usd < 0
    assert swap_cards["pgvector_postgres"].cost_delta_label.startswith("-$")

    # Filtering hides requested badge categories or restricts to compatible-only.
    no_compliance = filter_component_cards(
        cards, hide_badges={BadgeType.COMPLIANCE_BLOCK}
    )
    assert all(
        BadgeType.COMPLIANCE_BLOCK not in c.badge_types for c in no_compliance
    )
    only_mem = filter_component_cards(cards, slot_filter=ProductionSlot.MEMORY_RETRIEVAL)
    assert all(c.component.slot == ProductionSlot.MEMORY_RETRIEVAL for c in only_mem)


def test_plate_readiness_gate_blocked_and_ready() -> None:
    req = build_default_requirements()

    # Empty plate -> Blocked.
    empty_eval = evaluate_plate_state(build_plate_for_preset("empty", req), req)
    assert empty_eval.prod_ready is False
    assert empty_eval.status_label == "Prod Ready: Blocked"
    assert len(empty_eval.missing_slots) == 6

    # Complete Option A plate -> Ready.
    ready_plate = build_plate_for_preset("option_a", req)
    ready_eval = evaluate_plate_state(ready_plate, req)
    assert ready_eval.prod_ready is True
    assert ready_eval.status_label == "Prod Ready: Ready"

    # Budget violation -> Blocked.
    tight_budget_req = req.model_copy(update={"monthly_budget_usd": 50.0})
    budget_eval = evaluate_plate_state(ready_plate, tight_budget_req)
    assert budget_eval.prod_ready is False
    assert budget_eval.status_label == "Prod Ready: Blocked"
    assert any("budget cap" in reason.lower() for reason in budget_eval.block_reasons)

    # VPC violation -> Blocked.
    vpc_bad_plate = dict(ready_plate)
    vpc_bad_plate[ProductionSlot.LLM_GATEWAY] = "direct_openrouter_saas"
    vpc_eval = evaluate_plate_state(vpc_bad_plate, req)
    assert vpc_eval.prod_ready is False
    assert any("vpc" in reason.lower() for reason in vpc_eval.block_reasons)


def test_worker_trays_and_validate_updates_shared_session_state() -> None:
    req = build_default_requirements()
    plate = build_plate_for_preset("option_a", req)
    plate_eval = evaluate_plate_state(plate, req)

    trays = build_worker_trays(req, plate_eval)
    assert trays[0]["tray_name"] == "Supervisor Tray"
    assert len(trays) == 1 + req.topology.handoffs_per_request

    state = _SessionState()
    validated = validate_and_update_session_state(state, plate, req)
    assert validated.prod_ready is True
    assert state["requirements"] == req
    assert state["slot_overrides"] == {slot: cid for slot, cid in plate.items() if cid}
    assert state["plate_validation"].status_label == "Prod Ready: Ready"


def test_critique_my_plate_calls_openrouter_with_token_guard() -> None:
    req = build_default_requirements()
    plate = build_plate_for_preset("option_a", req)
    plate_eval = evaluate_plate_state(plate, req)

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        payload = PlateCritiqueOutput(
            verdict="ready",
            summary="Plate satisfies VPC and latency SLAs.",
            strengths=["Low latency Python ThreadPoolExecutor runtime."],
            risks=[],
            recommended_swaps=[],
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": payload.model_dump_json()}}]}
        )

    client = OpenRouterClient(api_key="test-key", transport=httpx.MockTransport(handler))
    critique = critique_plate_via_openrouter(plate_eval, req, client=client)
    client.close()

    assert critique.verdict == "ready"
    assert len(captured) == 1
    assert captured[0]["max_tokens"] >= 1500
    assert "NEVER recalculate" in captured[0]["messages"][0]["content"]


def test_app_navigation_renders_stack_builder_with_shared_state(monkeypatch) -> None:
    fake_st = _FakeStreamlit(active_screen="Stack Builder", click_button="Validate & Update")
    fake_components_v1 = types.ModuleType("streamlit.components.v1")
    fake_components_v1.html = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_components = types.ModuleType("streamlit.components")
    fake_components.v1 = fake_components_v1  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.setitem(sys.modules, "streamlit.components", fake_components)
    monkeypatch.setitem(sys.modules, "streamlit.components.v1", fake_components_v1)
    monkeypatch.setattr(app, "st", fake_st)

    app.main()

    assert fake_st.page_configs[0]["layout"] == "wide"
    # 3-column component grid must be invoked.
    assert 3 in fake_st.columns_specs
    # Multi-agent default renders Supervisor + Worker tabbed trays.
    assert any("Supervisor Tray" in tabs for tabs in fake_st.tabs_calls)
    assert "Critique My Plate" in fake_st.buttons_seen
    assert "Validate & Update" in fake_st.buttons_seen
    # Compliance-incompatible cards render disabled "Blocked" action buttons.
    assert "Blocked" in fake_st.buttons_seen
    # Validate & Update populated shared slot_overrides in session_state.
    assert len(fake_st.session_state.slot_overrides) == len(REQUIRED_SLOTS)

    # Switch shared state to Single Agent -> renders divided plate (no worker tray tabs).
    fake_st_single = _FakeStreamlit(active_screen="Stack Builder")
    fake_st_single.session_state = fake_st.session_state
    fake_st_single.session_state.requirements = apply_topology_switch(
        fake_st.session_state.requirements, ArchitecturePattern.SINGLE_AGENT
    )
    monkeypatch.setitem(sys.modules, "streamlit", fake_st_single)
    monkeypatch.setattr(app, "st", fake_st_single)

    app.main()
    assert fake_st_single.tabs_calls == []
