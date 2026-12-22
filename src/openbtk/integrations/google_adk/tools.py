"""``DeidEngine`` and ``GuardrailPipeline`` exposed as Google ADK tools.

Mirrors the CrewAI adapter's shape (``openbtk.integrations.crewai``): ADK's
own documented, idiomatic way to add a tool is a plain Python function with
real type hints and a docstring, wrapped in ``google.adk.tools.FunctionTool``
-- which introspects the function to build its schema -- rather than a
hand-built ``types.FunctionDeclaration``. Each class here is a thin
``FunctionTool`` subclass binding that function to an already-constructed
openbtk component, for the same reason the CrewAI tools wrap an
already-constructed ``DeidEngine``/``GuardrailPipeline``: a policy decision
(``sends_data_offsite``, recognizer choice, which guardrails run) is made
once, where that component is built, never reopened by a tool call
(ADR-0011's 12.2.7 policy carry-through).

Each tool also writes its outcome into ``tool_context.state`` under a
colon-namespaced key (``openbtk:...``) -- ADK's own session-state mechanism,
not a side channel -- so a later tool or agent in the same session can see
that a payload was already de-identified or already checked, satisfying
roadmap task 12.2.5's third piece ("session state") concretely rather than
only "agents" and "tools". Colon-containing keys bypass a host app's own
``state_schema`` validation (``google.adk.sessions.state``'s own doc: "ADK
keeps its own state under ``<owner>:<key>`` names"), and a bare (unprefixed)
key is session-scoped by ADK's own convention -- visible for the rest of
this session, not persisted forever and not leaked to other sessions.

Return values carry only what the wrapped component's own schemas already
treat as safe to surface -- see ``openbtk.integrations.crewai.tools``, whose
docstring explains this in full; the two adapters return the same shape.

``ToolContext`` is imported for real here, not only under ``TYPE_CHECKING``:
``FunctionTool`` resolves the wrapped method's annotations at runtime via
``typing.get_type_hints()`` to build its schema, which needs every annotated
name -- including ``ToolContext`` -- to exist in the function's real
``__globals__``, not just a stringified annotation (``from __future__ import
annotations``) resolvable only by a type checker.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext  # noqa: TC002 -- needed at runtime, see module docstring

if TYPE_CHECKING:
    from openbtk.deid import DeidEngine
    from openbtk.guardrails.pipeline import GuardrailPipeline


class OpenBTKDeidentifyTool(FunctionTool):
    """De-identify clinical text as a Google ADK tool.

    Construct it with ``engine=`` -- a ``DeidEngine`` configured with
    whatever mode, recall bias and recognizers the caller has already
    chosen; this tool does not expose those as call-time arguments, so an
    agent cannot loosen a policy decision made outside it.

    Example:
        >>> import contextlib, io
        >>> from openbtk.deid import DeidEngine, DeidMode
        >>> with contextlib.redirect_stdout(io.StringIO()):  # registry logging
        ...     tool = OpenBTKDeidentifyTool(engine=DeidEngine(mode=DeidMode.TAG))
        >>> tool.name
        'deidentify_clinical_text'
    """

    def __init__(self, *, engine: DeidEngine) -> None:
        self.engine = engine
        super().__init__(self.deidentify_clinical_text)

    def deidentify_clinical_text(
        self, text: str, patient_id: str, tool_context: ToolContext
    ) -> dict[str, Any]:
        """De-identify a piece of clinical text before using it elsewhere
        in the session.

        Returns the de-identified text plus an audit report -- entity
        counts and a residual-risk estimate, never the detected values
        themselves.

        Args:
            text: The document text to de-identify.
            patient_id: Stable identifier for cross-call consistency
                (SURROGATE/DATE_SHIFT modes) -- should already be a
                hashed/pseudonymous value by the time it reaches here.
        """
        result = self.engine.deidentify(text, patient_id=patient_id)
        report = result.report.model_dump(mode="json")
        tool_context.state["openbtk:last_deid_report"] = report
        return {"text": result.text, "report": report}


class OpenBTKGuardrailTool(FunctionTool):
    """Check a payload against one or more openbtk guardrails as a Google
    ADK tool.

    Construct it with ``pipeline=`` -- a ``GuardrailPipeline`` already
    composed with whichever guardrails (PHI leakage, terminology validity,
    groundedness, dose plausibility) the caller wants checked, in order.
    Never raises and never rewrites the payload: an agent decides what to
    do with a failed check.

    Example:
        >>> import contextlib, io
        >>> from openbtk.guardrails.phi_leakage import PHILeakageGuardrail
        >>> from openbtk.guardrails.pipeline import GuardrailPipeline
        >>> with contextlib.redirect_stdout(io.StringIO()):  # registry logging
        ...     tool = OpenBTKGuardrailTool(
        ...         pipeline=GuardrailPipeline([PHILeakageGuardrail()])
        ...     )
        >>> tool.name
        'check_guardrails'
    """

    def __init__(self, *, pipeline: GuardrailPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(self.check_guardrails)

    def check_guardrails(
        self, payload: str, tool_context: ToolContext
    ) -> dict[str, Any]:
        """Check text -- typically an agent's own draft output -- against
        openbtk's clinical guardrails before returning it.

        Reports whether each guardrail passed; never silently rewrites the
        text.

        Args:
            payload: The text to check.
        """
        result = self.pipeline.run(payload)
        outcome = {
            "passed": result.passed,
            "short_circuited": result.short_circuited,
            "results": [
                {
                    "guardrail_key": r.guardrail_key,
                    "passed": r.passed,
                    "severity": r.severity.value,
                    "message": r.message,
                    "details": r.details,
                }
                for r in result.results
            ],
        }
        tool_context.state["openbtk:last_guardrail_result"] = outcome
        return outcome
