"""OpenBTKReader against the real llama-index-core BaseReader contract."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document

from openbtk.core.base import BaseLoader
from openbtk.data.clinical_text.schemas import ClinicalTextRecord
from openbtk.integrations.llama_index import OpenBTKReader

if TYPE_CHECKING:
    from collections.abc import Iterator


class _TwoNoteLoader(BaseLoader[str, ClinicalTextRecord]):
    """Yields two fixed records, recording whether it was ever fully drained."""

    def __init__(self) -> None:
        self.drained = False

    def load(self, source: str) -> Iterator[ClinicalTextRecord]:
        yield ClinicalTextRecord(record_id="n1", source="demo", text=f"{source}: first")
        yield ClinicalTextRecord(
            record_id="n2", source="demo", text=f"{source}: second"
        )
        self.drained = True


class TestReader:
    def test_is_a_llama_index_reader(self) -> None:
        assert isinstance(OpenBTKReader(_TwoNoteLoader()), BaseReader)

    def test_loader_is_exposed(self) -> None:
        loader = _TwoNoteLoader()
        assert OpenBTKReader(loader).loader is loader

    def test_load_data_returns_a_document_per_record(self) -> None:
        docs = OpenBTKReader(_TwoNoteLoader()).load_data("note")
        assert [d.text for d in docs] == ["note: first", "note: second"]
        assert all(isinstance(d, Document) for d in docs)

    def test_lazy_load_data_streams_without_draining_the_loader_upfront(self) -> None:
        loader = _TwoNoteLoader()
        gen = OpenBTKReader(loader).lazy_load_data("note")
        first = next(iter(gen))
        assert first.text == "note: first"
        assert loader.drained is False


class _EmptyLoader(BaseLoader[str, ClinicalTextRecord]):
    def load(self, source: str) -> Iterator[ClinicalTextRecord]:
        return iter(())


class TestEmptySource:
    def test_a_source_with_no_records_yields_no_documents(self) -> None:
        assert OpenBTKReader(_EmptyLoader()).load_data("x") == []
