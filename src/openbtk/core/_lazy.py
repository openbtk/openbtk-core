"""Lazy-import helper for heavy, optional-feeling dependencies.

``pip install openbtk`` installs every functional dependency up front (see
ADR-0010) -- there is no "zero extras" install surface left to protect. What
this module still protects is import *speed*: ``import openbtk.data.clinical_text``
must stay fast even though scispaCy, torch and friends are on disk, because a
bare module-level ``import torch`` would pay torch's full import cost for
every caller of that module, not just the caller who actually needed torch.

Rule (docs/09_CODING_STANDARDS.md section 4): heavy imports live inside
methods or ``__init__``, resolved via :func:`require`, never as a bare
module-level ``import``.

:func:`require` also still earns its keep as a safety net: if a dependency is
missing despite being declared (a broken or manually trimmed environment),
the resulting error is a clear ``MissingDependencyError`` instead of a raw
``ModuleNotFoundError`` deep inside a third-party stack trace.

This module is private (leading underscore) -- it is plumbing for component
authors, not part of the public API in docs/04_API_DESIGN.md.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from openbtk.core.errors import MissingDependencyError

if TYPE_CHECKING:
    from types import ModuleType

# Process-wide cache so repeated require() calls for the same module (e.g. one
# per component instantiation) do not re-run importlib's module search on
# every call. importlib.import_module already caches in sys.modules, but this
# avoids the dict lookup and attribute chain on the hot path.
_CACHE: dict[str, ModuleType] = {}


def require(module: str, *, extra: str) -> ModuleType:
    """Import a dependency openbtk declares, or raise an actionable error.

    Args:
        module: Dotted module path to import, e.g. ``"scispacy"`` or
            ``"fhir.resources"``.
        extra: The feature area this module belongs to, e.g. ``"text"``.
            Carried in ``.context`` for programmatic handling / telemetry;
            since ADR-0010 it is no longer a real ``pyproject.toml`` extra
            (those are now empty no-op aliases), so it is not used to build
            an install command.

    Returns:
        The imported module.

    Raises:
        MissingDependencyError: If the module cannot be imported. Since
            ``pip install openbtk`` declares every such module as a direct
            dependency (ADR-0010), this should only happen in a broken or
            manually trimmed environment; the message points at reinstalling
            openbtk rather than naming a (now meaningless) extra.
            ``.context`` carries ``module`` and ``extra`` for programmatic
            handling.

    Example:
        >>> mod = require("json", extra="never-missing")  # stdlib, always present
        >>> mod.__name__
        'json'
    """
    cached = _CACHE.get(module)
    if cached is not None:
        return cached

    try:
        imported = importlib.import_module(module)
    except ImportError as e:
        raise MissingDependencyError(
            f"'{module}' is required for this component but is not installed.\n"
            "openbtk declares it as a direct dependency (see ADR-0010) -- "
            "this usually means the environment is broken or incomplete.\n"
            "Try:  pip install --force-reinstall openbtk",
            context={"module": module, "extra": extra},
        ) from e

    _CACHE[module] = imported
    return imported
