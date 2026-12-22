"""OpenBTKNodeParser against the real llama-index-core NodeParser contract."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.node_parser import NodeParser
from llama_index.core.schema import Document, NodeRelationship

from openbtk.core.base import BaseChunker
from openbtk.core.schemas import TextSpan
from openbtk.data.clinical_text.schemas import ClinicalTextChunk, ClinicalTextRecord
from openbtk.integrations.llama_index import OpenBTKNodeParser

if TYPE_CHECKING:
    from collections.abc import Iterator


class _TwoWordChunker(BaseChunker[ClinicalTextRecord, ClinicalTextChunk]):
    """Splits the text on whitespace into one chunk per word."""

    def chunk(self, record: ClinicalTextRecord) -> Iterator[ClinicalTextChunk]:
        offset = 0
        for i, word in enumerate(record.text.split()):
            start = record.text.index(word, offset)
            end = start + len(word)
            offset = end
            yield ClinicalTextChunk(
                chunk_id=f"{record.record_id}:{i}",
                record_id=record.record_id,
                text=word,
                span=TextSpan(start=start, end=end, label="chunk", confidence=1.0),
                token_count=1,
            )


class TestNodeParser:
    def test_is_a_llama_index_node_parser(self) -> None:
        assert isinstance(OpenBTKNodeParser(chunker=_TwoWordChunker()), NodeParser)

    def test_get_nodes_from_documents_yields_one_node_per_chunk(self) -> None:
        nodes = OpenBTKNodeParser(chunker=_TwoWordChunker()).get_nodes_from_documents(
            [Document(text="Plan: rest and fluids.", doc_id="n1")]
        )
        assert [n.text for n in nodes] == ["Plan:", "rest", "and", "fluids."]

    def test_each_node_links_back_to_its_source_document(self) -> None:
        doc = Document(text="Plan: rest.", doc_id="n1")
        parser = OpenBTKNodeParser(chunker=_TwoWordChunker())
        nodes = parser.get_nodes_from_documents([doc])
        source = nodes[0].relationships[NodeRelationship.SOURCE]
        assert source.node_id == doc.doc_id

    def test_a_record_with_no_chunks_yields_no_nodes(self) -> None:
        class _Empty(BaseChunker[ClinicalTextRecord, ClinicalTextChunk]):
            def chunk(self, record: ClinicalTextRecord) -> Iterator[ClinicalTextChunk]:
                return iter(())

        nodes = OpenBTKNodeParser(chunker=_Empty()).get_nodes_from_documents(
            [Document(text="x", doc_id="n1")]
        )
        assert nodes == []

    def test_multiple_input_documents_are_each_chunked_independently(self) -> None:
        docs = [Document(text="a b", doc_id="n1"), Document(text="c d e", doc_id="n2")]
        parser = OpenBTKNodeParser(chunker=_TwoWordChunker())
        assert [n.text for n in parser.get_nodes_from_documents(docs)] == [
            "a",
            "b",
            "c",
            "d",
            "e",
        ]
