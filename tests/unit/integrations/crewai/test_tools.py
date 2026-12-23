"""OpenBTKDeidentifyTool/OpenBTKGuardrailTool against the real crewai.tools
BaseTool contract."""

from __future__ import annotations

import contextlib
import io
from typing import Any

import pytest

pytest.importorskip("crewai")

from crewai.tools import BaseTool

from openbtk.core.base import BaseGuardrail
from openbtk.core.schemas import GuardrailResult, GuardrailSeverity
from openbtk.deid import DeidEngine, DeidMode
from openbtk.guardrails.phi_leakage import PHILeakageGuardrail
from openbtk.guardrails.pipeline import GuardrailPipeline
from openbtk.integrations.crewai import OpenBTKDeidentifyTool, OpenBTKGuardrailTool

_SSN_VALUE = "123-45-6789"  # phi-fixture-ok: synthetic, unassigned test value
_SSN_TEXT = f"Patient SSN: {_SSN_VALUE}."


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


class TestOpenBTKDeidentifyTool:
    def test_is_a_crewai_tool(self) -> None:
        assert isinstance(_deid_tool(), BaseTool)

    def test_args_schema_requires_text_and_patient_id(self) -> None:
        fields = _deid_tool().args_schema.model_fields
        assert set(fields) == {"text", "patient_id"}
        assert fields["text"].is_required()
        assert fields["patient_id"].is_required()

    def test_run_returns_deidentified_text_and_a_report(self) -> None:
        tool = _deid_tool(mode=DeidMode.TAG)
        result = tool.run(text=_SSN_TEXT, patient_id="p1")
        assert result["text"] == "Patient SSN: [SSN]."
        assert result["report"]["entity_counts"] == {"ssn": 1}

    def test_run_on_clean_text_reports_no_entities(self) -> None:
        tool = _deid_tool()
        result = tool.run(text="No identifiers here.", patient_id="p1")
        assert result["text"] == "No identifiers here."
        assert result["report"]["entity_counts"] == {}

    def test_report_never_contains_the_detected_value(self) -> None:
        tool = _deid_tool(mode=DeidMode.TAG)
        result = tool.run(text=_SSN_TEXT, patient_id="p1")
        assert _SSN_VALUE not in str(result["report"])

    def test_two_calls_with_the_same_patient_id_are_consistent(self) -> None:
        tool = _deid_tool(mode=DeidMode.SURROGATE)
        first = tool.run(text=_SSN_TEXT, patient_id="p1")
        second = tool.run(text=_SSN_TEXT, patient_id="p1")
        assert first["text"] == second["text"]


def _guardrail_tool(pipeline: GuardrailPipeline) -> OpenBTKGuardrailTool:
    return OpenBTKGuardrailTool(pipeline=pipeline)


def _passing(key: str = "g.a") -> _FixedGuardrail:
    return _FixedGuardrail(key, passed=True, severity=GuardrailSeverity.INFO)


def _blocking(key: str = "g.block") -> _FixedGuardrail:
    return _FixedGuardrail(key, passed=False, severity=GuardrailSeverity.BLOCK)


class TestOpenBTKGuardrailTool:
    def test_is_a_crewai_tool(self) -> None:
        tool = _guardrail_tool(GuardrailPipeline([_passing()]))
        assert isinstance(tool, BaseTool)

    def test_args_schema_requires_payload(self) -> None:
        tool = _guardrail_tool(GuardrailPipeline([_passing()]))
        fields = tool.args_schema.model_fields
        assert set(fields) == {"payload"}
        assert fields["payload"].is_required()

    def test_a_passing_pipeline_reports_passed(self) -> None:
        tool = _guardrail_tool(GuardrailPipeline([_passing()]))
        result = tool.run(payload="anything")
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
        result = tool.run(payload="anything")
        assert result["passed"] is False
        assert result["short_circuited"] is True
        assert [r["guardrail_key"] for r in result["results"]] == ["g.block"]

    def test_real_phi_leakage_guardrail_flags_phi(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):  # registry logging
            tool = _guardrail_tool(GuardrailPipeline([PHILeakageGuardrail()]))
        result = tool.run(payload=_SSN_TEXT)
        assert result["passed"] is False
        assert result["results"][0]["guardrail_key"] == "guardrail.general.phi_leakage"

    def test_the_payload_text_itself_never_appears_in_the_result(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):  # registry logging
            tool = _guardrail_tool(GuardrailPipeline([PHILeakageGuardrail()]))
        result = tool.run(payload=_SSN_TEXT)
        assert _SSN_VALUE not in str(result)
