"""The default configuration against identifiers written in many shapes.

``test_deid_f1`` proves nothing regresses on one fixed shape per category. This
file asks the question a user has: does the value still leave the text when it
is written another common way? Every sample must be covered end to end, so a
half-redacted phone number fails here even though relaxed-overlap scoring would
count it as found.

Synthetic and written by this project, like the corpus it uses: a regression
gate, not evidence of accuracy on real clinical notes.
"""

from __future__ import annotations

import pytest

from fixtures.varied_phi_formats import (
    CLINICAL_TEXT_WITHOUT_PHI,
    samples,
    shape_ids,
)
from openbtk.deid.engine import DeidEngine
from openbtk.deid.merger import SpanMerger
from openbtk.deid.recognizers.rule import RuleRecognizer
from openbtk.deid.schemas import DeidMode


@pytest.mark.parametrize("shape", shape_ids())
def test_every_sample_is_found_whole_with_the_right_category(shape: str) -> None:
    for text, category, value, start in samples(shape):
        merged = SpanMerger().merge(RuleRecognizer().detect(text))
        found = [(d.category, d.span.start, d.span.end) for d in merged]
        assert found == [(category, start, start + len(value))], text


@pytest.mark.parametrize("shape", shape_ids())
def test_nothing_but_the_identifier_is_redacted(shape: str) -> None:
    engine = DeidEngine(mode=DeidMode.REDACT)
    for text, _, value, _ in samples(shape, n=5):
        result = engine.deidentify(text, patient_id="p1").text
        assert result == text.replace(value, "[REDACTED]")


@pytest.mark.parametrize("text", CLINICAL_TEXT_WITHOUT_PHI)
def test_clinical_text_without_identifiers_is_left_alone(text: str) -> None:
    assert RuleRecognizer().detect(text) == []


@pytest.mark.parametrize("shape", shape_ids())
def test_date_shift_never_fails_or_leaks_on_any_shape(shape: str) -> None:
    engine = DeidEngine(mode=DeidMode.DATE_SHIFT, consistency_key=b"k" * 32)
    for text, _, value, _ in samples(shape):
        assert value not in engine.deidentify(text, patient_id="p1").text
