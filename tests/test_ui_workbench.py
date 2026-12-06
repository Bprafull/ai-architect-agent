"""Unit tests for the Streamlit workbench view-models, layout contract, and chat."""

from __future__ import annotations

import json
import sys
import types
from contextlib import contextmanager
from typing import Any

import httpx

import app
from core.openrouter_client import OpenRouterClient
from core.schemas import ArchitecturePattern, ProductionSlot, TopologyConfig
from core.stack_engine import evaluate_stack
from ui.screen_workbench import (
    apply_enterprise_preset,
    build_default_requirements,
    build_guardrails_evals_summary,
    build_kpi_cards,
    build_mcp_memory_summary,
    build_mermaid_diagram,
    build_option_comparison_rows,
    get_enterprise_scenario_presets,
    handle_discovery_chat_turn,
)


class _SessionState(dict):
    """Attribute-accessible dict mimicking st.session_state."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class _FakeWidgetContainer:
    """Minimal Streamlit widget & layout stub for exercising app.main() without a server."""

    def __init__(self, recorder: dict[str, Any]) -> None:
        self._rec = recorder

    def __enter__(self) -> "_FakeWidgetContainer":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    @contextmanager
    def _noop_ctx(self):
        yield self

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in {"sidebar", "container", "expander", "chat_message", "spinner", "status"}:
            return lambda *a, **kw: self._noop_ctx()
        return lambda *a, **kw: None

    def update(self, **kwargs: Any) -> None:
        self._rec.setdefault("status_updates", []).append(kwargs)

    def columns(self, spec: Any, **kwargs: Any) -> list["_FakeWidgetContainer"]:
        count = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
        self._rec["columns_calls"].append(spec)
        return [_FakeWidgetContainer(self._rec) for _ in range(count)]

    def tabs(self, names: list[str]) -> list["_FakeWidgetContainer"]:
        self._rec["tabs"] = list(names)
        return [_FakeWidgetContainer(self._rec) for _ in names]

    def metric(self, label: str, value: Any, delta: Any = None, **kwargs: Any) -> None:
        self._rec["metrics"].append({"label": label, "value": value, "delta": delta})

    def markdown(self, body: str, **kwargs: Any) -> None:
        self._rec.setdefault("markdowns", []).append(body)

    def text_input(self, label: str, value: str = "", **kwargs: Any) -> str:
        self._rec.setdefault("text_inputs", []).append(label)
        return value

    def selectbox(self, label: str, options: list[Any], index: int = 0, **kwargs: Any) -> Any:
        return options[index]

    def multiselect(self, label: str, options: list[Any], default: list[Any] | None = None, **kwargs: Any) -> list[Any]:
        return list(default or [])

    def number_input(self, label: str, value: Any = 0, **kwargs: Any) -> Any:
        return value

    def slider(self, label: str, value: Any = 0.0, **kwargs: Any) -> Any:
        return value

    def checkbox(self, label: str, value: bool = False, **kwargs: Any) -> bool:
        return value

    def button(self, label: str, **kwargs: Any) -> bool:
        self._rec.setdefault("buttons_seen", []).append(label)
        return self._rec.get("click_button") == label

    def chat_input(self, placeholder: str, **kwargs: Any) -> None:
        self._rec["chat_input_placeholder"] = placeholder
        return None


def test_build_kpi_cards_returns_four_live_metrics() -> None:
    req = build_default_requirements()
    evaluation, calc = evaluate_stack(req)
    cards = build_kpi_cards(calc, evaluation, req)

    assert len(cards) == 4
    labels = [c["label"] for c in cards]
    assert labels == [
        "Peak Load (RPS)",
        "Monthly Total TCO",
        "Prompt Cache Savings",
        "End-to-End P50 Latency",
    ]
    assert "RPS" in cards[0]["value"]
    assert "Peak TPM" in cards[0]["delta"]
    assert cards[1]["value"].startswith("$")


def test_build_mermaid_diagram_for_both_topologies() -> None:
    sup_req = build_default_requirements()
    sup_eval, _ = evaluate_stack(sup_req)
    sup_diagram = build_mermaid_diagram(sup_req, sup_eval)
    assert "flowchart TD" in sup_diagram
    assert "Supervisor<br/>" in sup_diagram
    assert "Worker 1<br/>" in sup_diagram
    assert "Worker 2<br/>" in sup_diagram

    single_req = sup_req.model_copy(
        update={
            "topology": TopologyConfig(
                pattern=ArchitecturePattern.SINGLE_AGENT,
                primary_model_id="anthropic/claude-sonnet-4.6",
                turns_per_request=2,
            )
        }
    )
    single_eval, _ = evaluate_stack(single_req)
    single_diagram = build_mermaid_diagram(single_req, single_eval)
    assert "Single Agent<br/>" in single_diagram
    assert "Worker 1<br/>" not in single_diagram


def test_option_abc_comparison_and_tabs_data() -> None:
    req = build_default_requirements()
    rows = build_option_comparison_rows(req)
    assert len(rows) == 3
    assert rows[0]["Option"].startswith("Option A")
    assert rows[1]["Option"].startswith("Option B")
    assert rows[2]["Option"].startswith("Option C")
    assert all(len(row["Slots"]) == len(ProductionSlot) for row in rows)

    evaluation, calc = evaluate_stack(req)
    mcp = build_mcp_memory_summary(req, evaluation, calc)
    assert len(mcp["mcp_connectors"]) == 2
    assert all(c["pii_scrubbed"] is True for c in mcp["mcp_connectors"])

    ge = build_guardrails_evals_summary(req, evaluation, calc)
    assert len(ge["pii_pipeline"]) == 3
    assert len(ge["slo_targets"]) == 3


def test_discovery_chat_offline_and_openrouter_mock() -> None:
    req = build_default_requirements()
    evaluation, calc = evaluate_stack(req)

    offline_reply = handle_discovery_chat_turn("Why VPC?", req, evaluation, calc, client=None)
    assert "OPENROUTER_API_KEY" in offline_reply
    assert f"${evaluation.monthly_total_tco_usd:,.2f}" in offline_reply

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "VPC keeps PII inside private subnets."}}]},
        )

    client = OpenRouterClient(api_key="test-key", transport=httpx.MockTransport(handler))
    online_reply = handle_discovery_chat_turn(
        "Explain VPC choice", req, evaluation, calc, client=client
    )
    client.close()

    assert online_reply == "VPC keeps PII inside private subnets."
    assert len(captured) == 1
    assert captured[0]["max_tokens"] >= 1500
    assert "NEVER recalculate" in captured[0]["messages"][0]["content"]


def test_app_main_configures_wide_layout_tabs_kpis_and_chat(monkeypatch) -> None:
    recorder: dict[str, Any] = {
        "page_config": None,
        "tabs": [],
        "metrics": [],
        "columns_calls": [],
        "html_calls": [],
    }
    fake_st = _FakeWidgetContainer(recorder)
    fake_st.session_state = _SessionState()  # type: ignore[attr-defined]
    fake_st.sidebar = _FakeWidgetContainer(recorder)  # type: ignore[attr-defined]

    def set_page_config(**kwargs: Any) -> None:
        recorder["page_config"] = kwargs

    fake_st.set_page_config = set_page_config  # type: ignore[attr-defined]

    fake_components_v1 = types.ModuleType("streamlit.components.v1")
    fake_components_v1.html = lambda html, **kw: recorder["html_calls"].append(html)  # type: ignore[attr-defined]
    fake_components = types.ModuleType("streamlit.components")
    fake_components.v1 = fake_components_v1  # type: ignore[attr-defined]
    fake_st.components = fake_components  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.setitem(sys.modules, "streamlit.components", fake_components)
    monkeypatch.setitem(sys.modules, "streamlit.components.v1", fake_components_v1)
    monkeypatch.setattr(app, "st", fake_st)

    app.main()

    assert recorder["page_config"]["layout"] == "wide"
    assert recorder["page_config"]["initial_sidebar_state"] == "expanded"
    assert recorder["tabs"] == [
        "Option A/B/C Comparison",
        "Architect Chat",
        "Run Multi-Agent Review",
        "Mermaid Source",
    ]
    assert [0.44, 0.56] in recorder["columns_calls"]
    assert any("1. Experience &amp; Edge" in md for md in recorder.get("markdowns", []))
    assert any(m["label"] == "Monthly Total TCO" for m in recorder["metrics"])
    assert any(m["label"] == "P95 Latency" for m in recorder["metrics"])
    assert any(m["label"] == "Peak TPM" for m in recorder["metrics"])
    assert recorder["chat_input_placeholder"]
    assert "Run Architect" in recorder["buttons_seen"]
    assert "Generate Tailored Questions" in recorder["buttons_seen"]
    assert "Jump to Stack Builder" in recorder["buttons_seen"]
    # Built-in "? How to Use" guide and single shared API key input appear.
    assert recorder["text_inputs"].count("OPENROUTER_API_KEY") == 1


def test_enterprise_presets_compact_kpis_and_status_trace(monkeypatch) -> None:
    presets = get_enterprise_scenario_presets()
    assert set(presets.keys()) == {"support_copilot", "hipaa_intake", "quote_to_cash"}
    assert presets["support_copilot"]["requirements"].topology.worker_model_id == "anthropic/claude-haiku-4.5"

    hipaa_req, hipaa_prompt = apply_enterprise_preset("hipaa_intake")
    assert "HIPAA" in hipaa_req.compliance_requirements
    assert hipaa_req.topology.pattern == ArchitecturePattern.SINGLE_AGENT
    assert "HIPAA" in hipaa_prompt

    q2c_req, _ = apply_enterprise_preset("quote_to_cash")
    assert "PCI-DSS" in q2c_req.compliance_requirements
    assert q2c_req.data_residency == "EU"
    assert presets["quote_to_cash"]["label"] == "Quote-to-Cash ERP"

    evaluation, calc = evaluate_stack(build_default_requirements())
    assert evaluation.badges == []
    cards = build_kpi_cards(calc, evaluation, build_default_requirements())
    # Whole-dollar compact formatting and second-based latency prevent metric truncation.
    assert "." not in cards[1]["value"]
    assert cards[3]["value"].endswith("s") or cards[3]["value"].endswith("ms")

    # Clicking Run Architect triggers st.status trace cleanly without API key.
    recorder: dict[str, Any] = {
        "page_config": None,
        "tabs": [],
        "metrics": [],
        "columns_calls": [],
        "html_calls": [],
        "click_button": "Run Architect",
    }
    fake_st = _FakeWidgetContainer(recorder)
    fake_st.session_state = _SessionState()  # type: ignore[attr-defined]
    fake_st.sidebar = _FakeWidgetContainer(recorder)  # type: ignore[attr-defined]
    fake_st.set_page_config = lambda **kw: None  # type: ignore[attr-defined]

    fake_components_v1 = types.ModuleType("streamlit.components.v1")
    fake_components_v1.html = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_components = types.ModuleType("streamlit.components")
    fake_components.v1 = fake_components_v1  # type: ignore[attr-defined]
    fake_st.components = fake_components  # type: ignore[attr-defined]

    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.setitem(sys.modules, "streamlit.components", fake_components)
    monkeypatch.setitem(sys.modules, "streamlit.components.v1", fake_components_v1)
    monkeypatch.setattr(app, "st", fake_st)

    app.main()
    assert len(recorder["status_updates"]) == 1
    assert recorder["status_updates"][0]["state"] == "complete"
