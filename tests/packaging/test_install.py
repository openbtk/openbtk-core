"""Installation and import integrity.

These tests exist because the v1 codebase was never importable: three package
names coexisted (the directory ``src/``, imports of ``openbtk.*``, and
``opentbtk.*`` -- a typo appearing 79 times), and ``pyproject.toml`` declared a
wheel package that was absent from disk. Nothing caught it because the only
verification ever run was ``py_compile``, which resolves no imports.

Every test here would have failed on the v1 tree. See ADR-0003.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Every public package, imported here to prove the import graph resolves.
PUBLIC_MODULES = [
    "openbtk",
    "openbtk.core",
    "openbtk.deid",
    "openbtk.deid.recognizers",
    "openbtk.data",
    "openbtk.data.clinical_text",
    "openbtk.data.ehr",
    "openbtk.terminology",
    "openbtk.embeddings",
    "openbtk.llms",
    "openbtk.retrieval",
    "openbtk.guardrails",
    "openbtk.pipelines",
    "openbtk.eval",
    "openbtk.integrations",
    "openbtk.cli",
]


def test_package_imports() -> None:
    """The package imports at all. This is not a trivial assertion here."""
    import openbtk

    assert openbtk is not None


def test_version_is_a_string() -> None:
    import openbtk

    assert isinstance(openbtk.__version__, str)
    assert openbtk.__version__


@pytest.mark.parametrize("module_name", PUBLIC_MODULES)
def test_public_module_imports(module_name: str) -> None:
    """Every public module actually imports (the v1 failure mode).

    A heavy import at module scope (``import torch``, ``import spacy``) would
    slow down every caller of that module, even one who never needed it --
    see ``test_no_heavy_import_at_module_scope``, which is what actually
    catches that now. Heavy imports belong inside methods, behind
    ``openbtk.core._lazy.require()``.
    """
    module = importlib.import_module(module_name)
    assert module.__doc__, f"{module_name} is missing a module docstring"


def test_package_is_installed_not_path_relative() -> None:
    """The imported package comes from an installation, not the CWD.

    Run from outside the repository (as CI does), a path-relative import cannot
    satisfy this -- which is the entire point of the src/ layout.
    """
    import openbtk

    location = Path(openbtk.__file__).resolve()
    assert location.name == "__init__.py"
    assert location.parent.name == "openbtk"


def test_imports_from_a_different_working_directory(tmp_path: Path) -> None:
    """Import succeeds with the CWD outside the repository."""
    result = subprocess.run(
        [sys.executable, "-c", "import openbtk; print(openbtk.__version__)"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()


def test_py_typed_marker_is_present() -> None:
    """PEP 561 marker, so downstream mypy sees our annotations."""
    import openbtk

    assert (Path(openbtk.__file__).parent / "py.typed").is_file()


def test_no_forbidden_package_names() -> None:
    """No ``opentbtk`` typo, no ``src.`` imports. The v1 killer.

    A pre-commit hook and a CI step enforce this too; this test makes it fail
    in the suite as well, so it cannot be bypassed with --no-verify.
    """
    self_path = Path(__file__).resolve()
    offenders: list[str] = []
    for path in REPO_ROOT.rglob("*.py"):
        if any(
            part in {".git", ".venv", "build", "dist", "__pycache__"}
            for part in path.parts
        ):
            continue
        if path.resolve() == self_path:
            continue  # this file names the forbidden strings in order to detect them
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if "opentbtk" in line or "from src." in line or "import src." in line:
                offenders.append(
                    f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}"
                )
    assert not offenders, "Forbidden package names found:\n" + "\n".join(offenders)


def test_import_time_generous_ceiling() -> None:
    """A gross regression test for cold-import time, not the strict budget.

    docs/04_API_DESIGN.md section 2 requires ``import openbtk`` to complete
    in under 500ms regardless of what ``pip install openbtk`` put on disk
    (ADR-0010 made that everything; the speed guarantee was always about
    lazy imports, never about what is absent). That figure was verified
    manually against a genuinely clean install (no dev tooling): steady
    state came to ~330-350ms, with the dominant costs being structlog
    (~94ms, a declared core dependency), importlib.metadata (~100ms, needed
    for __version__), and pydantic's schema-building for our own models
    (~35ms).

    This test cannot enforce that exact figure: CI's own environment
    installs `[dev]`, which pulls in `rich` transitively (via import-linter
    and twine, NOT via openbtk or structlog -- confirmed by `pip show
    structlog` declaring no dependencies), inflating measured import time to
    450-513ms across otherwise-identical runs on the very machine this test
    was written on. A strict 500ms assertion here would be flaky for a
    reason that has nothing to do with a real regression.

    So: a generous ceiling here catches an actual mistake (a heavy top-level
    import added by accident), while the real <500ms production claim is
    re-verified periodically against a clean, zero-dev-tools install -- not
    by this test.
    """
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import time; t0 = time.perf_counter(); import openbtk; "
            "print((time.perf_counter() - t0) * 1000)",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    elapsed_ms = float(result.stdout.strip())
    assert elapsed_ms < 2000, (
        f"import openbtk took {elapsed_ms:.0f}ms, over the generous 2000ms "
        "regression ceiling. This does not itself mean the <500ms production "
        "budget is broken (see this test's docstring) but is worth investigating."
    )


_HEAVY_MODULES = {
    "torch",
    "transformers",
    "spacy",
    "scispacy",
    "medspacy",
    "presidio_analyzer",
    "presidio_anonymizer",
    # langchain_core/langgraph are deliberately NOT here: they are allowed at
    # module scope in exactly one place, openbtk.integrations.langchain, and
    # that specific allowance is already enforced more precisely by the
    # import-linter "LangChain confined to its adapter" contract and
    # tests/packaging/test_langchain_isolation.py (ADR-0001).
    "fhir",
    "pyarrow",
    "hl7apy",
    "faiss",
    "chromadb",
    "qdrant_client",
    "openai",
    "anthropic",
    "boto3",
    "google",
    "rouge_score",
}


def test_no_heavy_import_at_module_scope() -> None:
    """Every heavy dependency ships unconditionally since ADR-0010, which
    retired the old "six dependencies, hard limit" rule this test used to
    enforce by counting ``pyproject.toml`` entries. What still matters, and
    what this test checks instead, is the mechanism ADR-0010 explicitly kept:
    heavy imports live inside methods via ``require()``, never at module
    scope -- that is what keeps ``import openbtk`` fast (see
    ``test_import_time_generous_ceiling``) regardless of what is installed.
    A bare ``import torch`` at module scope would no longer raise
    ``ImportError`` in CI (everything is installed), so only a static check
    like this one -- not "does it still import" -- can catch the regression.
    """
    import ast

    offenders: list[str] = []
    for path in (REPO_ROOT / "src" / "openbtk").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            # Only module-scope statements: skip anything nested inside a
            # function/method/class body, and skip `if TYPE_CHECKING:` blocks
            # (those imports never execute).
            if not isinstance(node, ast.Module):
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.If) and (
                    (
                        isinstance(stmt.test, ast.Name)
                        and stmt.test.id == "TYPE_CHECKING"
                    )
                    or (
                        isinstance(stmt.test, ast.Attribute)
                        and stmt.test.attr == "TYPE_CHECKING"
                    )
                ):
                    continue
                dotted: list[str] = []
                if isinstance(stmt, ast.Import):
                    dotted = [alias.name for alias in stmt.names]
                elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                    dotted = [stmt.module]
                # google.adk and google.genai (the latter needed for
                # google.genai.types.Content/Part, which this adapter builds
                # and inspects directly) are allowed at module scope in
                # exactly one place, openbtk.integrations.google_adk -- like
                # langchain_core above, but carved out by path+prefix rather
                # than dropped from _HEAVY_MODULES entirely, because "google"
                # is a shared namespace package: google.genai used at module
                # scope anywhere else (e.g. openbtk.llms.vertex, which loads
                # it lazily via require() instead) must stay caught by this
                # test.
                if path.parent.name == "google_adk" and all(
                    d.split(".")[:2] in (["google", "adk"], ["google", "genai"])
                    for d in dotted
                ):
                    continue
                names = [d.split(".")[0] for d in dotted]
                hit = set(names) & _HEAVY_MODULES
                if hit:
                    offenders.append(
                        f"{path.relative_to(REPO_ROOT)}:{stmt.lineno}: {hit}"
                    )
    assert not offenders, (
        "Heavy import at module scope -- move inside the method that needs "
        "it, via openbtk.core._lazy.require():\n" + "\n".join(offenders)
    )
