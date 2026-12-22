"""Google ADK interoperability adapter.

``google-adk`` ships unconditionally with ``pip install openbtk``
(ADR-0010), but this remains the ONLY package in Openbtk permitted to
*import* it (ADR-0011) -- confinement is an architectural property, not an
installation one. Unlike the LangChain/LlamaIndex/CrewAI adapters, this is
NOT also enforced by an import-linter "forbidden" contract: import-linter
can only forbid a whole top-level external package, never a dotted
submodule such as ``google.adk``, and ``google.adk`` shares the ``google``
namespace package with ``google.genai``, which ``openbtk.llms.vertex``
already imports unconditionally elsewhere -- see the comment above the
``google-adk`` dependency declaration in ``pyproject.toml``. Confinement is
enforced instead by ``tests/packaging/test_google_adk_isolation.py``, a
runtime import-blocking check, plus the dedicated ``test-no-google-adk`` CI
job. Importing this module without ``google.adk`` importable (a broken
environment) raises ``MissingDependencyError``; nothing else in Openbtk is
affected, and the rest of the suite runs without it.

Roadmap task 12.2.5 names three pieces -- agents, tools, session state --
all covered here:

* ``OpenBTKLlm`` -- a ``BaseLLMProvider`` as a ``google.adk`` ``BaseLlm``,
  so an ``LlmAgent`` can run on any model openbtk already wraps (**agents**).
* ``OpenBTKDeidentifyTool`` / ``OpenBTKGuardrailTool`` -- a ``DeidEngine``
  and a ``GuardrailPipeline`` as ``FunctionTool``s any agent can call
  (**tools**), each recording its outcome into ``tool_context.state``
  (**session state**) -- see ``openbtk.integrations.google_adk.tools`` for
  why that is 12.2.7's policy carry-through made concrete for ADK.
"""

from __future__ import annotations

import warnings

from openbtk.core._lazy import require

with warnings.catch_warnings():
    # google-adk's own import chain pulls in google-cloud-aiplatform's
    # vertexai.preview.rag (for VertexAiRagMemoryService), which on the
    # FIRST import of google.adk in a process emits two warnings that are
    # neither this project's nor google-adk's own bug, just upstream
    # deprecation noise surfaced at the wrong layer -- confirmed in a bare
    # `python -c "import google.adk"`:
    #   FutureWarning: google-cloud-storage < 3.0.0 support is being removed
    #   UserWarning: vertexai.preview.rag is deprecated
    # Harmless (the module still imports and works -- verified directly),
    # but this project's pytest config turns every warning into an error
    # except DeprecationWarning (`[tool.pytest.ini_options] filterwarnings`),
    # so left unfiltered either one would fail any test that imports this
    # adapter. Scoped to exactly these two message/category pairs so an
    # unrelated, genuinely new warning elsewhere still surfaces.
    warnings.filterwarnings(
        "ignore",
        message=r"Support for google-cloud-storage < 3\.0\.0",
        category=FutureWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"The `vertexai\.preview\.rag` module is deprecated",
        category=UserWarning,
    )
    require("google.adk", extra="google_adk")

from openbtk.integrations.google_adk.llms import OpenBTKLlm
from openbtk.integrations.google_adk.tools import (
    OpenBTKDeidentifyTool,
    OpenBTKGuardrailTool,
)

__all__ = [
    "OpenBTKDeidentifyTool",
    "OpenBTKGuardrailTool",
    "OpenBTKLlm",
]
