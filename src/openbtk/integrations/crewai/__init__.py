"""CrewAI interoperability adapter.

``crewai`` ships unconditionally with ``pip install openbtk`` (ADR-0010),
but this remains the ONLY package in Openbtk permitted to *import* CrewAI,
enforced by an import-linter contract (ADR-0011) -- confinement is an
architectural property, not an installation one. Importing this module
without ``crewai`` importable (a broken environment) raises
``MissingDependencyError``; nothing else in Openbtk is affected, and the
rest of the suite runs without it.

Unlike the LangChain and LlamaIndex adapters, CrewAI's documented
extension point is its tool interface, not a provider interface -- so this
adapter exposes openbtk components as tools (roadmap task 12.2.3):

* ``OpenBTKDeidentifyTool`` -- a ``DeidEngine`` as a CrewAI ``BaseTool``
* ``OpenBTKGuardrailTool`` -- a ``GuardrailPipeline`` as a CrewAI ``BaseTool``
"""

from __future__ import annotations

import warnings

from openbtk.core._lazy import require

with warnings.catch_warnings():
    # crewai 1.15.54's own import chain (crewai -> ... ->
    # crewai.memory.unified_memory -> crewai.rag.embeddings.factory) trips
    # Python's import machinery into an ImportWarning ("Cannot set an
    # attribute on 'crewai.rag' for child module 'embeddings'") on the
    # FIRST import of the package in a process -- confirmed in a bare
    # `python -c "import crewai"`, so this is upstream crewai's own
    # submodule-shadowing, not anything openbtk does. Harmless (the module
    # still imports and works -- verified directly), but this project's
    # pytest config turns every warning into an error
    # (`[tool.pytest.ini_options] filterwarnings`), so left unfiltered it
    # would fail any test that imports this adapter. Scoped to exactly this
    # message/category so an unrelated, genuinely new ImportWarning
    # elsewhere still surfaces.
    warnings.filterwarnings(
        "ignore",
        message=r"Cannot set an attribute on 'crewai\.rag'",
        category=ImportWarning,
    )
    require("crewai", extra="crewai")

from openbtk.integrations.crewai.tools import (
    OpenBTKDeidentifyTool,
    OpenBTKGuardrailTool,
)

__all__ = [
    "OpenBTKDeidentifyTool",
    "OpenBTKGuardrailTool",
]
