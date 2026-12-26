"""OpenBTKDeidentifyTool/OpenBTKGuardrailTool against the real google.adk.tools
FunctionTool contract, including a real (not stubbed) ToolContext so writes
to session state are genuinely exercised."""

from __future__ import annotations

import asyncio
import contextlib
import io
from typing import Any

import pytest

pytest.importorskip("google.adk")

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import (
    InvocationContext,
    new_invocation_context_id,
)
from google.adk.sessions import InMemorySessionService
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext

from openbtk.core.base import BaseGuardrail
from openbtk.core.schemas import GuardrailResult, GuardrailSeverity
from openbtk.deid import DeidEngine, DeidMode
from openbtk.guardrails.phi_leakage import PHILeakageGuardrail
from openbtk.guardrails.pipeline import GuardrailPipeline
from openbtk.integrations.google_adk import OpenBTKDeidentifyTool, OpenBTKGuardrailTool

_SSN_VALUE = "123-45-6789"  # phi-fixture-ok: synthetic, unassigned test value
_SSN_TEXT = f"Patient SSN: {_SSN_VALUE}."


class _NoopAgent(BaseAgent):
    async def _run_async_impl(self, ctx: Any) -> Any:
        return
        yield  # pragma: no cover -- makes this a generator function


def _tool_context() -> ToolContext:
    async def _build() -> ToolContext:
        service = InMemorySessionService()
        session = await service.create_session(app_name="app", user_id="u1")
        agent = _NoopAgent(name="noop")
        ctx = InvocationContext(
            session_service=service,
            invocation_id=new_invocation_context_id(),
            agent=agent,
            session=session,
        )
        return ToolContext(ctx)

    return asyncio.run(_build())


def _run_tool(tool: FunctionTool, args: dict[str, Any], tc: ToolContext) -> Any:
    return asyncio.run(tool.run_async(args=args, tool_context=tc))


class _FixedGuardrail(BaseGuardrail):
    """A real, minimal BaseGuardrail returning a fixed result -- the same
    double tests/unit/guardrails/test_pipeline.py uses to drive
    GuardrailPipeline's own logic without depending on a real guardrail's
    specific detection behaviour."""

    def __init__(self, key: str, *, passed: bool, severity: GuardrailSeverity) -> None:
        self.registry_key = key
        self._passed = passed
        self._severity = severity

    def check(self, payload: Any) -> GuardrailResult:
        return GuardrailResult(
            passed=self._passed,
            severity=self._severity,
            guardrail_key=self.registry_key,
            message="ok" if self._passed else "failed",
        )


def _deid_tool(**kwargs: Any) -> OpenBTKDeidentifyTool:
    with contextlib.redirect_stdout(io.StringIO()):  # registry logging
        engine = DeidEngine(**kwargs)
    return OpenBTKDeidentifyTool(engine=engine)


def _declared_arguments(tool: FunctionTool) -> set[str]:
    """The argument names an LLM is shown. google-adk 1.x declares them in
    ``parameters``; 2.x declares them in ``parameters_json_schema``."""
    declaration = tool._get_declaration()
    assert declaration is not None
    declared = declaration.model_dump(exclude_none=True)
    schema = declared.get("parameters") or declared["parameters_json_schema"]
    return set(schema["properties"])


class TestOpenBTKDeidentifyTool:
    def test_is_a_google_adk_function_tool(self) -> None:
        assert isinstance(_deid_tool(), FunctionTool)

    def test_tool_context_is_excluded_from_the_llm_visible_schema(self) -> None:
        assert _declared_arguments(_deid_tool()) == {"text", "patient_id"}

    def test_run_async_returns_deidentified_text_and_a_report(self) -> None:
        tool = _deid_tool(mode=DeidMode.TAG)
        result = _run_tool(
            tool, {"text": _SSN_TEXT, "patient_id": "p1"}, _tool_context()
        )
        assert result["text"] == "Patient SSN: [SSN]."
        assert result["report"]["entity_counts"] == {"ssn": 1}

    def test_run_async_on_clean_text_reports_no_entities(self) -> None:
        tool = _deid_tool()
        result = _run_tool(
            tool, {"text": "No identifiers here.", "patient_id": "p1"}, _tool_context()
        )
        assert result["text"] == "No identifiers here."
        assert result["report"]["entity_counts"] == {}

    def test_report_never_contains_the_detected_value(self) -> None:
        tool = _deid_tool(mode=DeidMode.TAG)
        result = _run_tool(
            tool, {"text": _SSN_TEXT, "patient_id": "p1"}, _tool_context()
        )
        assert _SSN_VALUE not in str(result["report"])

    def test_writes_its_report_into_session_state(self) -> None:
        tool = _deid_tool(mode=DeidMode.TAG)
        tc = _tool_context()
        result = _run_tool(tool, {"text": _SSN_TEXT, "patient_id": "p1"}, tc)
        assert tc.state["openbtk:last_deid_report"] == result["report"]


def _guardrail_tool(pipeline: GuardrailPipeline) -> OpenBTKGuardrailTool:
    return OpenBTKGuardrailTool(pipeline=pipeline)


def _passing(key: str = "g.a") -> _FixedGuardrail:
    return _FixedGuardrail(key, passed=True, severity=GuardrailSeverity.INFO)


def _blocking(key: str = "g.block") -> _FixedGuardrail:
    return _FixedGuardrail(key, passed=False, severity=GuardrailSeverity.BLOCK)


class TestOpenBTKGuardrailTool:
    def test_is_a_google_adk_function_tool(self) -> None:
        tool = _guardrail_tool(GuardrailPipeline([_passing()]))
        assert isinstance(tool, FunctionTool)

    def test_tool_context_is_excluded_from_the_llm_visible_schema(self) -> None:
        tool = _guardrail_tool(GuardrailPipeline([_passing()]))
        assert _declared_arguments(tool) == {"payload"}

    def test_a_passing_pipeline_reports_passed(self) -> None:
        tool = _guardrail_tool(GuardrailPipeline([_passing()]))
        result = _run_tool(tool, {"payload": "anything"}, _tool_context())
        assert result == {
            "passed": True,
            "short_circuited": False,
            "results": [
                {
                    "guardrail_key": "g.a",
                    "passed": True,
                    "severity": "info",
                    "message": "ok",
                    "details": {},
                }
            ],
        }

    def test_a_blocking_guardrail_short_circuits_later_ones(self) -> None:
        tool = _guardrail_tool(GuardrailPipeline([_blocking(), _passing("g.never")]))
        result = _run_tool(tool, {"payload": "anything"}, _tool_context())
        assert result["passed"] is False
        assert result["short_circuited"] is True
        assert [r["guardrail_key"] for r in result["results"]] == ["g.block"]

    def test_real_phi_leakage_guardrail_flags_phi(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):  # registry logging
            tool = _guardrail_tool(GuardrailPipeline([PHILeakageGuardrail()]))
        result = _run_tool(tool, {"payload": _SSN_TEXT}, _tool_context())
        assert result["passed"] is False
        assert result["results"][0]["guardrail_key"] == "guardrail.general.phi_leakage"

    def test_the_payload_text_itself_never_appears_in_the_result(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):  # registry logging
            tool = _guardrail_tool(GuardrailPipeline([PHILeakageGuardrail()]))
        result = _run_tool(tool, {"payload": _SSN_TEXT}, _tool_context())
        assert _SSN_VALUE not in str(result)

    def test_writes_its_outcome_into_session_state(self) -> None:
        tool = _guardrail_tool(GuardrailPipeline([_passing()]))
        tc = _tool_context()
        result = _run_tool(tool, {"payload": "anything"}, tc)
        assert tc.state["openbtk:last_guardrail_result"] == result
