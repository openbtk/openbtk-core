"""``DeidEngine`` and ``GuardrailPipeline`` exposed as CrewAI tools.

Unlike the LangChain and LlamaIndex adapters (which bridge openbtk
components into those frameworks' own provider interfaces: embeddings,
chat models, retrievers), CrewAI's documented third-party extension point
is its tool interface (``crewai.tools.BaseTool``). Roadmap task 12.2.3
scopes this adapter accordingly: expose de-identification and guardrails
as tools any crew's agents can call, rather than re-bridging providers a
second time.

Each tool wraps an already-constructed openbtk component (a ``DeidEngine``
or a ``GuardrailPipeline``) rather than taking configuration at call time.
This mirrors ``OpenBTKEmbedding``/``OpenBTKLLM``'s own ``from_registry()``
pattern (``openbtk.integrations.llama_index``): any policy decision --
``sends_data_offsite``, recognizer choice, which guardrails run -- is made
once, where the component is constructed, not reopened by an agent's tool
call (ADR-0011's 12.2.7 policy carry-through).

Return values carry only what the wrapped component's own schemas already
treat as safe to surface -- ``DeidReport`` never holds detected content
(docs/06_SECURITY_COMPLIANCE.md), and ``GuardrailResult`` carries offsets
and category names, never the offending substrings.
"""

from __future__ import annotations

from typing import Any

from crewai.tools import BaseTool

from openbtk.deid import DeidEngine  # noqa: TC001 -- pydantic field type
from openbtk.guardrails.pipeline import GuardrailPipeline  # noqa: TC001


class OpenBTKDeidentifyTool(BaseTool):
    """De-identify clinical text as a CrewAI tool.

    Construct it with ``engine=`` -- a ``DeidEngine`` configured with
    whatever mode, recall bias and recognizers the caller has already
    chosen; this tool does not expose those as call-time arguments, so a
    crew cannot loosen a policy decision made outside it.

    Example:
        >>> import contextlib, io
        >>> from openbtk.deid import DeidEngine, DeidMode
        >>> with contextlib.redirect_stdout(io.StringIO()):  # registry logging
        ...     tool = OpenBTKDeidentifyTool(
        ...         engine=DeidEngine(mode=DeidMode.SURROGATE)
        ...     )
        >>> result = tool.run(text="Patient SSN: 123-45-6789.", patient_id="p1")
        >>> report = result["report"]
        >>> report["entity_counts"] == {"ssn": 1}
        True
    """

    name: str = "De-identify clinical text"
    description: str = (
        "De-identify a piece of clinical text before using it elsewhere in "
        "the crew. Returns the de-identified text plus an audit report -- "
        "entity counts and a residual-risk estimate, never the detected "
        "values themselves."
    )
    engine: DeidEngine

    def _run(self, text: str, patient_id: str) -> dict[str, Any]:
        """De-identify ``text``.

        Args:
            text: The document text to de-identify.
            patient_id: Stable identifier for cross-call consistency
                (SURROGATE/DATE_SHIFT modes) -- should already be a
                hashed/pseudonymous value by the time it reaches here.
        """
        result = self.engine.deidentify(text, patient_id=patient_id)
        return {"text": result.text, "report": result.report.model_dump(mode="json")}


class OpenBTKGuardrailTool(BaseTool):
    """Check a payload against one or more openbtk guardrails as a CrewAI tool.

    Construct it with ``pipeline=`` -- a ``GuardrailPipeline`` already
    composed with whichever guardrails (PHI leakage, terminology validity,
    groundedness, dose plausibility) the caller wants checked, in order.
    Never raises and never rewrites the payload: a crew's agent decides
    what to do with a failed check.

    Example:
        >>> import contextlib, io
        >>> from openbtk.guardrails.phi_leakage import PHILeakageGuardrail
        >>> with contextlib.redirect_stdout(io.StringIO()):  # registry logging
        ...     tool = OpenBTKGuardrailTool(
        ...         pipeline=GuardrailPipeline([PHILeakageGuardrail()])
        ...     )
        >>> result = tool.run(payload="Patient SSN: 123-45-6789.")
        >>> result["passed"]
        False
    """

    name: str = "Check OpenBTK guardrails"
    description: str = (
        "Check a piece of text -- typically an agent's own draft output -- "
        "against openbtk's clinical guardrails before returning it. Reports "
        "whether each guardrail passed; never silently rewrites the text."
    )
    pipeline: GuardrailPipeline

    def _run(self, payload: str) -> dict[str, Any]:
        """Run every guardrail in ``pipeline`` over ``payload``."""
        result = self.pipeline.run(payload)
        return {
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
