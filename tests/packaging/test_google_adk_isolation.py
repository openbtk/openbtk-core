"""ADR-0011, enforced mechanically: nothing outside
``openbtk.integrations.google_adk`` may need Google ADK.

Unlike the LangChain/LlamaIndex/CrewAI adapters, this confinement is NOT also
backed by an import-linter "forbidden" contract -- import-linter can only
forbid a whole top-level external package, never a dotted submodule such as
``google.adk``, and ``google.adk`` shares the ``google`` namespace package
with ``google.genai``, which ``openbtk.llms.vertex`` already imports
unconditionally elsewhere (see the comment above the ``google-adk``
dependency declaration in ``pyproject.toml``). This test -- blocking only
``google.adk`` itself, not the whole ``google`` namespace -- is the real
enforcement, together with the ``test-no-google-adk`` CI job (which really
does not install google-adk) proving the same thing from the other side.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

_BLOCKER = textwrap.dedent(
    """
    import importlib.abc, sys

    class _Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "google.adk" or name.startswith("google.adk."):
                raise ImportError(f"blocked for the ADR-0011 test: {name}")
            return None

    sys.meta_path.insert(0, _Block())
    """
)


def _run(body: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _BLOCKER + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        check=False,
        # The walk imports every other adapter too (only google.adk is
        # blocked here), and google-adk's own dependency tree is large --
        # generous headroom for a cold-cache run under load, confirmed once
        # not a hang.
        timeout=240,
    )


def test_every_module_outside_the_adapter_imports_without_google_adk() -> None:
    proc = _run(
        """
        import importlib, pkgutil, sys
        import openbtk

        # Skip every adapter, not just this one: each adapter's own isolation
        # test already proves the rest of openbtk survives its absence, and
        # a sibling adapter may genuinely be absent here too (this walk runs
        # for real, unblocked, inside e.g. the test-no-llama-index CI job,
        # which also uninstalls llama-index -- importing it there would
        # raise MissingDependencyError and fail this test for an unrelated
        # reason, confirmed empirically).
        OTHER_ADAPTERS = (
            "openbtk.integrations.langchain",
            "openbtk.integrations.llama_index",
            "openbtk.integrations.crewai",
            "openbtk.integrations.google_adk",
        )

        def names(package):
            # Not pkgutil.walk_packages: it imports every package to recurse,
            # which would import the adapter itself.
            for info in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
                if info.name.startswith(OTHER_ADAPTERS):
                    continue
                yield info.name
                if info.ispkg:
                    yield from names(importlib.import_module(info.name))

        failed = {}
        imported = 0
        for name in names(openbtk):
            try:
                importlib.import_module(name)
                imported += 1
            except Exception as e:  # report every failure, not just the first
                failed[name] = f"{type(e).__name__}: {e}"

        leaked = sorted(
            m for m in sys.modules if m == "google.adk" or m.startswith("google.adk.")
        )
        assert imported > 30, f"walked suspiciously few modules: {imported}"
        assert not failed, failed
        assert not leaked, leaked
        print("ok", imported)
        """
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().splitlines()[-1].startswith("ok")


def test_the_adapter_fails_with_an_actionable_message_when_absent() -> None:
    proc = _run(
        """
        from openbtk.core.errors import MissingDependencyError
        try:
            import openbtk.integrations.google_adk
        except MissingDependencyError as e:
            assert "google.adk" in str(e), str(e)
            assert "pip install --force-reinstall openbtk" in str(e), str(e)
            print("ok")
        else:
            raise SystemExit("adapter imported although google.adk is blocked")
        """
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "ok"
