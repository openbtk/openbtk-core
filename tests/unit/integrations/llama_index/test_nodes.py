"""ClinicalTextChunk <-> TextNode and ClinicalTextRecord <-> Document, against
the real llama-index-core schema classes."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.schema import Document, TextNode

from openbtk.core.errors import ProcessingError
from openbtk.core.schemas import LinkedEntity, TextSpan
from openbtk.data.clinical_text.schemas import ClinicalTextChunk, ClinicalTextRecord
from openbtk.deid.schemas import DeidStatus
from openbtk.integrations.llama_index import (
    chunk_to_node,
    document_to_record,
    node_to_chunk,
    record_to_document,
)


def _chunk(**over: Any) -> ClinicalTextChunk:
    base: dict[str, Any] = {
        "chunk_id": "n1:0",
        "record_id": "n1",
        "text": "Plan: rest and fluids.",
        "span": TextSpan(start=10, end=32, label="chunk", confidence=1.0),
        "section": "Plan",
        "token_count": 6,
        "metadata": {"page": 2},
    }
    base.update(over)
    return ClinicalTextChunk(**base)


def _record(**over: Any) -> ClinicalTextRecord:
    base: dict[str, Any] = {
        "record_id": "n1",
        "source": "synthea",
        "text": "Chief Complaint: chest pain.",
    }
    base.update(over)
    return ClinicalTextRecord(**base)


class TestChunkToNode:
    def test_fields_land_where_llama_index_expects_them(self) -> None:
        node = chunk_to_node(_chunk())
        assert isinstance(node, TextNode)
        assert node.text == "Plan: rest and fluids."
        assert node.id_ == "n1:0"
        assert (node.start_char_idx, node.end_char_idx) == (10, 32)
        assert node.metadata["record_id"] == "n1"
        assert node.metadata["section"] == "Plan"
        assert node.metadata["token_count"] == 6
        assert node.metadata["page"] == 2

    def test_a_chunk_without_section_or_entities_omits_those_keys(self) -> None:
        node = chunk_to_node(_chunk(section=None, metadata={}))
        assert "section" not in node.metadata
        assert "entities" not in node.metadata

    def test_metadata_colliding_with_a_reserved_key_is_refused_not_overwritten(
        self,
    ) -> None:
        with pytest.raises(ProcessingError, match="reserved") as exc:
            chunk_to_node(_chunk(metadata={"record_id": "mine"}))
        assert exc.value.context["reserved_keys"] == ["record_id"]
        assert "rest and fluids" not in str(exc.value)


class TestChunkRoundTrip:
    def test_chunk_survives_a_round_trip_unchanged(self) -> None:
        original = _chunk()
        assert node_to_chunk(chunk_to_node(original)) == original

    def test_entities_survive_the_round_trip(self) -> None:
        entity = LinkedEntity(
            text="fluids",
            span=TextSpan(start=0, end=6, label="CHEMICAL", confidence=0.9),
            cui="C0016286",
            codes={"SNOMED": "1"},
        )
        original = _chunk(entities=[entity])
        assert node_to_chunk(chunk_to_node(original)).entities == [entity]


class TestNodeToChunk:
    def test_a_foreign_node_needs_a_record_id_and_a_token_counter(self) -> None:
        node = TextNode(id_="d1", text="two words")
        chunk = node_to_chunk(node, record_id="r9", token_counter=lambda t: 2)
        assert (chunk.chunk_id, chunk.record_id, chunk.token_count) == ("d1", "r9", 2)
        assert (chunk.span.start, chunk.span.end) == (0, len("two words"))

    def test_token_count_is_never_estimated(self) -> None:
        with pytest.raises(ProcessingError, match="never estimated"):
            node_to_chunk(TextNode(id_="d1", text="x"), record_id="r")

    def test_missing_record_id_is_an_error(self) -> None:
        with pytest.raises(ProcessingError, match="record_id"):
            node_to_chunk(TextNode(id_="d1", text="x"), token_counter=lambda t: 1)

    def test_an_explicit_record_id_wins_over_metadata(self) -> None:
        node = chunk_to_node(_chunk())
        assert node_to_chunk(node, record_id="other").record_id == "other"

    def test_an_invalid_chunk_is_refused_without_echoing_its_content(self) -> None:
        node = TextNode(
            id_="d1",
            text="SECRET",
            metadata={"record_id": "r", "token_count": -1},
        )
        with pytest.raises(ProcessingError, match="not a valid chunk") as exc:
            node_to_chunk(node)
        assert "SECRET" not in str(exc.value)


class TestRecordToDocument:
    def test_fields_land_where_llama_index_expects_them(self) -> None:
        doc = record_to_document(
            _record(
                note_type="Discharge Summary",
                patient_ref="p1",
                encounter_ref="e1",
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            )
        )
        assert isinstance(doc, Document)
        assert doc.text == "Chief Complaint: chest pain."
        assert doc.doc_id == "n1"
        assert doc.metadata["source"] == "synthea"
        assert doc.metadata["note_type"] == "Discharge Summary"
        assert doc.metadata["patient_ref"] == "p1"
        assert doc.metadata["encounter_ref"] == "e1"
        assert doc.metadata["timestamp"] == "2026-01-01T00:00:00+00:00"
        assert doc.metadata["deid_status"] == DeidStatus.UNKNOWN.value

    def test_optional_fields_absent_omit_those_keys(self) -> None:
        doc = record_to_document(_record())
        keys = ("note_type", "patient_ref", "encounter_ref", "timestamp", "sections")
        for key in keys:
            assert key not in doc.metadata

    def test_metadata_colliding_with_a_reserved_key_is_refused_not_overwritten(
        self,
    ) -> None:
        with pytest.raises(ProcessingError, match="reserved") as exc:
            record_to_document(_record(metadata={"source": "mine"}))
        assert exc.value.context["reserved_keys"] == ["source"]
        assert "chest pain" not in str(exc.value)


class TestRecordRoundTrip:
    def test_record_survives_a_round_trip_unchanged(self) -> None:
        original = _record(
            note_type="Radiology",
            patient_ref="p1",
            encounter_ref="e1",
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            deid_status=DeidStatus.DEIDENTIFIED,
        )
        assert document_to_record(record_to_document(original)) == original

    def test_sections_survive_the_round_trip(self) -> None:
        original = _record(
            sections={"Plan": TextSpan(start=0, end=4, label="section", confidence=1.0)}
        )
        round_tripped = document_to_record(record_to_document(original))
        assert round_tripped.sections == original.sections


class TestDocumentToRecord:
    def test_a_foreign_document_defaults_its_source_to_llama_index(self) -> None:
        doc = Document(doc_id="d1", text="two words")
        record = document_to_record(doc)
        assert record.source == "llama_index"
        assert record.deid_status == DeidStatus.UNKNOWN

    def test_an_explicit_source_wins_over_metadata(self) -> None:
        doc = record_to_document(_record())
        assert document_to_record(doc, source="other").source == "other"

    def test_an_invalid_record_is_refused_without_echoing_its_content(self) -> None:
        doc = Document(doc_id="", text="SECRET")
        with pytest.raises(ProcessingError, match="not a valid record") as exc:
            document_to_record(doc)
        assert "SECRET" not in str(exc.value)
