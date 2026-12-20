"""MEDDOCAN de-identification benchmark freshness check (ADR-0009, roadmap
task 11.6).

Unlike the synthetic-corpus checks in ``test_benchmarks_doc.py``, this test
needs a real, externally downloaded corpus. MEDDOCAN is openly licensed
(CC BY 4.0, no DUA) but is still never vendored into this repository or
fetched automatically: a test that silently downloads on every run would
make the default suite depend on Zenodo being reachable, exactly what rule
11 and this project's offline-operation goal both forbid for ordinary code,
let alone a test.

Skipped by default, on the same two-level pattern
``tests/contract/test_terminology_contract.py`` already uses for its real
network call: ``OPENBTK_SLOW_TESTS=1`` opts in to tests that reach outside
the process, and a dataset-specific second variable supplies what that
particular test additionally needs (there, a UMLS API key; here, a local
path, since this corpus is open but still requires one).

To run for real::

    # see mkdocs/benchmarks.md "Running the MEDDOCAN benchmark yourself"
    # for the download + checksum-verify command
    export OPENBTK_SLOW_TESTS=1
    export OPENBTK_MEDDOCAN_TEST_PATH=/path/to/meddocan/test/brat
    pytest tests/accuracy/test_meddocan_f1.py -v
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from openbtk.data.clinical_text.datasets import MeddocanDataset
from openbtk.deid.engine import DeidEngine
from openbtk.eval.deid import evaluate_deid, format_markdown

_DOC = Path(__file__).resolve().parents[2] / "mkdocs" / "benchmarks.md"
_PATH_ENV_VAR = "OPENBTK_MEDDOCAN_TEST_PATH"
_TITLE = "MEDDOCAN (Spanish de-identification, open) -- recognizers: rule"


def _skip_unless_available() -> str:
    if os.environ.get("OPENBTK_SLOW_TESTS") != "1":
        pytest.skip(
            "downloads and scores a real external corpus; set OPENBTK_SLOW_TESTS=1"
        )
    path = os.environ.get(_PATH_ENV_VAR)
    if not path:
        pytest.skip(
            f"requires {_PATH_ENV_VAR} pointing at a downloaded MEDDOCAN "
            "test/brat directory -- see mkdocs/benchmarks.md, "
            '"Running the MEDDOCAN benchmark yourself"'
        )
    return path


def _published() -> str:
    text = _DOC.read_text(encoding="utf-8")
    match = re.search(
        r"<!-- benchmark:meddocan:start -->\n(.*?)\n<!-- benchmark:meddocan:end -->",
        text,
        re.DOTALL,
    )
    assert match is not None, "benchmark:meddocan markers missing from benchmarks.md"
    return match.group(1).strip()


def test_published_meddocan_table_matches_a_fresh_run() -> None:
    """The numbers in ``mkdocs/benchmarks.md`` must be the numbers the
    harness produces now, against the real corpus -- same discipline as
    ``test_benchmarks_doc.py`` applies to the synthetic tables, so a
    recognizer change that moves the real-corpus score cannot leave the
    docs quietly claiming the old one."""
    path = _skip_unless_available()
    documents = MeddocanDataset(path=path).load()
    result = evaluate_deid(DeidEngine(recognizers=["rule"]), documents)
    fresh = format_markdown(result, title=_TITLE).strip()
    assert _published() == fresh


def test_test_split_has_the_expected_document_count() -> None:
    """Guards against silently benchmarking the wrong split (train/dev
    have 500/250 documents; test has 250) -- a published number must say
    which split it is, and this confirms the path given actually is one."""
    path = _skip_unless_available()
    n = sum(1 for _ in MeddocanDataset(path=path).load())
    assert n == 250
