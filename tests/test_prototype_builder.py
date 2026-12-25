"""Unit tests for Markdown Blueprint, Jinja2 starter ZIPs, PII redaction, and 3-screen nav."""

from __future__ import annotations

import ast
import io
import json
import sys
import types
import zipfile
from typing import Any

import httpx

import app
from agents.prototype_builder import (
    StarterCustomization,
    build_blueprint_markdown,
    build_prototype_zip,
)
from core.openrouter_client import OpenRouterClient
from core.schemas import ArchitecturePattern, ProductionSlot, TopologyConfig
from ui.screen_stack_builder import build_plate_for_preset, evaluate_plate_state
from ui.screen_workbench import build_default_requirements

EXPECTED_STARTER_FILES = {
    "main.py",
    "guardrails.py",
    "mock_mcp_tools.py",
    "tests/test_starter.py",
    ".env.example",
    "requirements.txt",
    "README.md",
}


class _SessionState(dict):
    """Attribute-accessible dict mimicking st.session_state."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


class _FakeExportStreamlit:
    """Mocked Streamlit surface for testing 3-screen app.py navigation without AppTest."""

    def __init__(
        self,
        active_screen: str = "Blueprint Export",
        sandbox_override: bool = False,
    ) -> None:
        self.session_state = _SessionState()
        self.active_screen = active_screen
        self.sandbox_override = sandbox_override
        self.nav_options_seen: list[str] = []
        self.download_buttons: list[dict[str, Any]] = []
        self.successes: list[str] = []
        self.errors: list[str] = []
        self.codes: list[str] = []
        self.sidebar = self

    def __enter__(self) -> "_FakeExportStreamlit":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **kw: None

    def container(self, *args: Any, **kwargs: Any) -> "_FakeExportStreamlit":
        return self

    def expander(self, *args: Any, **kwargs: Any) -> "_FakeExportStreamlit":
        return self

    def columns(self, spec: Any, **kwargs: Any) -> list["_FakeExportStreamlit"]:
        count = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
        return [self for _ in range(count)]

    def radio(self, label: str, options: list[Any], index: int = 0, **kwargs: Any) -> Any:
        if label == "Workspace View":
            self.nav_options_seen = list(options)
            return self.active_screen
        return options[index]

    def checkbox(self, label: str, value: bool = False, **kwargs: Any) -> bool:
        if "Sandbox Override" in label:
            return self.sandbox_override
        return value

    def selectbox(self, label: str, options: list[Any], index: int = 0, **kwargs: Any) -> Any:
        return options[index] if options else None

    def text_input(self, label: str, value: str = "", **kwargs: Any) -> str:
        return value

    def download_button(self, label: str, data: Any, file_name: str = "", **kwargs: Any) -> bool:
        self.download_buttons.append(
            {
                "label": label,
                "file_name": file_name,
                "disabled": bool(kwargs.get("disabled", False)),
                "size": len(data),
            }
        )
        return False

    def code(self, body: str, **kwargs: Any) -> None:
        self.codes.append(body)

    def success(self, msg: str) -> None:
        self.successes.append(msg)

    def error(self, msg: str) -> None:
        self.errors.append(msg)


def _assert_zip_valid_and_parse_python(zip_bytes: bytes) -> dict[str, str]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert names == EXPECTED_STARTER_FILES
        contents = {name: zf.read(name).decode("utf-8") for name in names}

    for path, source in contents.items():
        if path.endswith(".py"):
            # Fails immediately if generated Jinja2 Python code has any syntax error.
            ast.parse(source, filename=path)
    return contents


def test_build_blueprint_markdown_has_all_eight_sections() -> None:
    req = build_default_requirements()
    plate = build_plate_for_preset("option_a", req)
    plate_eval = evaluate_plate_state(plate, req)

    md = build_blueprint_markdown(
        requirements=req,
        stack_plate=plate,
        plate_validation=plate_eval,
    )

    for idx in range(1, 9):
        assert f"## {idx}." in md
    assert "```mermaid" in md
    assert req.workload_name in md
    assert req.topology.primary_model_id in md
    assert f"${plate_eval.monthly_total_tco_usd:,.2f}" in md
    for slot in ProductionSlot:
        assert slot.value in md


def test_build_prototype_zip_single_agent_and_supervisor_workers() -> None:
    sup_req = build_default_requirements()
    sup_plate = build_plate_for_preset("option_a", sup_req)
    sup_bundle = build_prototype_zip(sup_req, stack_plate=sup_plate)

    assert sup_bundle.template_dir == "supervisor_workers_starter"
    assert sup_bundle.used_openrouter is False
    sup_files = _assert_zip_valid_and_parse_python(sup_bundle.zip_bytes)
    assert "ThreadPoolExecutor" in sup_files["main.py"]
    assert "MAX_HANDOFFS = 4" in sup_files["main.py"]
    assert sup_req.topology.primary_model_id in sup_files["main.py"]
    assert "MOCK_CONNECTORS_ONLY=true" in sup_files[".env.example"]

    single_req = sup_req.model_copy(
        update={
            "topology": TopologyConfig(
                pattern=ArchitecturePattern.SINGLE_AGENT,
                primary_model_id="anthropic/claude-sonnet-4.6",
                turns_per_request=2,
            )
        }
    )
    single_bundle = build_prototype_zip(single_req, stack_plate=sup_plate)
    assert single_bundle.template_dir == "single_agent_starter"
    assert single_bundle.used_openrouter is False
    single_files = _assert_zip_valid_and_parse_python(single_bundle.zip_bytes)
    assert "ThreadPoolExecutor" not in single_files["main.py"]
    assert "anthropic/claude-sonnet-4.6" in single_files["main.py"]


def test_generated_guardrails_pii_redaction_and_mock_connectors() -> None:
    req = build_default_requirements()
    bundle = build_prototype_zip(req)
    files = _assert_zip_valid_and_parse_python(bundle.zip_bytes)

    guardrails_ns: dict[str, Any] = {}
    exec(compile(files["guardrails.py"], "guardrails.py", "exec"), guardrails_ns)
    redact_pii = guardrails_ns["redact_pii"]

    sample = (
        "Contact jane.doe@enterprise.com or +1-415-555-0199; "
        "SSN 123-45-6789; Card 4111-2222-3333-4444; Key sk-or-v1-abc123456789."
    )
    cleaned = redact_pii(sample)
    assert "jane.doe@enterprise.com" not in cleaned
    assert "415-555-0199" not in cleaned
    assert "123-45-6789" not in cleaned
    assert "4111-2222-3333-4444" not in cleaned
    assert "sk-or-v1-abc123456789" not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_SSN]" in cleaned
    assert "[REDACTED_PAN]" in cleaned
    assert "[REDACTED_API_KEY]" in cleaned

    # Verify generated mock_mcp_tools.py executes cleanly offline without live credentials.
    guardrails_mod = types.ModuleType("guardrails")
    guardrails_mod.redact_pii = redact_pii  # type: ignore[attr-defined]
    prev_guardrails = sys.modules.get("guardrails")
    sys.modules["guardrails"] = guardrails_mod
    try:
        tools_ns: dict[str, Any] = {}
        exec(compile(files["mock_mcp_tools.py"], "mock_mcp_tools.py", "exec"), tools_ns)
        for connector in ("salesforce", "zendesk", "db"):
            out = tools_ns["dispatch_mock_tool"](connector, "Check alice@acme.io")
            assert out["live_credentials"] is False
            assert "alice@acme.io" not in out["query"]
    finally:
        if prev_guardrails is not None:
            sys.modules["guardrails"] = prev_guardrails
        else:
            sys.modules.pop("guardrails", None)


def test_prototype_zip_openrouter_customization_and_ast_safety() -> None:
    req = build_default_requirements()
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        custom = StarterCustomization(
            domain_system_prompt='You are "SupportCopilot"\nNever leak SSNs or keys.',
            sample_test_cases=[
                {
                    "name": "zendesk_escalation",
                    "user_input": "Check escalation for bob@acme.io",
                    "expected_tool": "zendesk",
                }
            ],
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": custom.model_dump_json()}}]},
        )

    client = OpenRouterClient(api_key="test-key", transport=httpx.MockTransport(handler))
    bundle = build_prototype_zip(req, client=client)
    client.close()

    assert bundle.used_openrouter is True
    assert len(captured) == 1
    assert captured[0]["max_tokens"] >= 1500
    files = _assert_zip_valid_and_parse_python(bundle.zip_bytes)
    assert "SupportCopilot" in files["main.py"]
    assert "zendesk_escalation" in files["tests/test_starter.py"]


def test_app_three_screen_navigation_and_export_gate(monkeypatch) -> None:
    req = build_default_requirements()
    ready_plate = build_plate_for_preset("option_a", req)

    fake_st = _FakeExportStreamlit(active_screen="Blueprint Export")
    fake_st.session_state.requirements = req
    fake_st.session_state.stack_plate = ready_plate
    fake_st.session_state.slot_overrides = {
        slot: cid for slot, cid in ready_plate.items() if cid
    }

    fake_components_v1 = types.ModuleType("streamlit.components.v1")
    fake_components_v1.html = lambda *a, **kw: None  # type: ignore[attr-defined]
    fake_components = types.ModuleType("streamlit.components")
    fake_components.v1 = fake_components_v1  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.setitem(sys.modules, "streamlit.components", fake_components)
    monkeypatch.setitem(sys.modules, "streamlit.components.v1", fake_components_v1)
    monkeypatch.setattr(app, "st", fake_st)

    app.main()

    assert fake_st.nav_options_seen == [
        "Architect Workbench",
        "Stack Builder",
        "Blueprint Export",
    ]
    assert len(fake_st.successes) == 1
    assert len(fake_st.download_buttons) == 2
    assert all(btn["disabled"] is False for btn in fake_st.download_buttons)
    assert any(btn["file_name"].endswith("_blueprint.md") for btn in fake_st.download_buttons)
    assert any(btn["file_name"].endswith(".zip") for btn in fake_st.download_buttons)

    # Blocked plate disables export unless Sandbox Override checkbox is enabled.
    fake_blocked = _FakeExportStreamlit(
        active_screen="Blueprint Export", sandbox_override=False
    )
    fake_blocked.session_state.requirements = req
    fake_blocked.session_state.stack_plate = build_plate_for_preset("empty", req)
    monkeypatch.setitem(sys.modules, "streamlit", fake_blocked)
    monkeypatch.setattr(app, "st", fake_blocked)

    app.main()
    assert len(fake_blocked.errors) == 1
    assert all(btn["disabled"] is True for btn in fake_blocked.download_buttons)

    fake_override = _FakeExportStreamlit(
        active_screen="Blueprint Export", sandbox_override=True
    )
    fake_override.session_state.requirements = req
    fake_override.session_state.stack_plate = build_plate_for_preset("empty", req)
    monkeypatch.setitem(sys.modules, "streamlit", fake_override)
    monkeypatch.setattr(app, "st", fake_override)

    app.main()
    assert all(btn["disabled"] is False for btn in fake_override.download_buttons)


def _single_agent_requirements():
    req = build_default_requirements()
    return req.model_copy(
        update={
            "topology": TopologyConfig(
                pattern=ArchitecturePattern.SINGLE_AGENT,
                primary_model_id="anthropic/claude-sonnet-4.6",
                turns_per_request=2,
            )
        }
    )


def test_generated_starters_redact_pii_in_outputs_and_pass_own_tests(tmp_path) -> None:
    """Extract both generated starters and run their bundled pytest suites offline."""
    import subprocess

    for label, req in (
        ("supervisor", build_default_requirements()),
        ("single", _single_agent_requirements()),
    ):
        bundle = build_prototype_zip(req)
        files = _assert_zip_valid_and_parse_python(bundle.zip_bytes)
        assert "redact_payload" in files["guardrails.py"]
        assert "redact_pii(" in files["main.py"] and "redact_payload(" in files["main.py"]
        assert "<<<BEGIN_UNTRUSTED_CONNECTOR_CONTEXT>>>" in files["main.py"]

        target = tmp_path / label
        with zipfile.ZipFile(io.BytesIO(bundle.zip_bytes)) as zf:
            zf.extractall(target)
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
            cwd=target,
            env={**__import__("os").environ, "PYTHONPATH": str(target), "OPENROUTER_API_KEY": ""},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "redacts_pii" in files["tests/test_starter.py"]