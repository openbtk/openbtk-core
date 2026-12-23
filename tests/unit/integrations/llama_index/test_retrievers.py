"""OpenBTKRetriever against the real llama-index-core BaseRetriever contract."""

from __future__ import annotations

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import QueryBundle

from openbtk.core.errors import RetrievalError
from openbtk.integrations.llama_index import OpenBTKEmbedding, OpenBTKRetriever

from .._doubles import BruteForceStore, OneHotEmbedding


def _retriever(**over: object) -> tuple[OpenBTKRetriever, BruteForceStore]:
    store = BruteForceStore()
    embed_model = OpenBTKEmbedding(provider=OneHotEmbedding())
    return OpenBTKRetriever(store, embed_model, **over), store  # type: ignore[arg-type]


class TestRetrieve:
    def test_is_a_llama_index_retriever(self) -> None:
        assert isinstance(_retriever()[0], BaseRetriever)

    def test_retrieve_returns_nodes_with_the_stores_own_scores(self) -> None:
        retriever, store = _retriever()
        store.upsert(
            ["a", "b"],
            OneHotEmbedding().embed(["apple", "banana"]),
            [{"text": "apple"}, {"text": "banana"}],
        )
        hits = retriever.retrieve("avocado")
        assert hits[0].node.id_ == "a"
        assert hits[0].node.text == "apple"
        assert hits[0].score == 1.0

    def test_query_bundle_input_works_the_same_as_a_plain_string(self) -> None:
        retriever, store = _retriever()
        store.upsert(["a"], OneHotEmbedding().embed(["apple"]), [{"text": "apple"}])
        hits = retriever.retrieve(QueryBundle(query_str="apple"))
        assert hits[0].node.text == "apple"

    def test_similarity_top_k_limits_the_results(self) -> None:
        retriever, store = _retriever(similarity_top_k=1)
        store.upsert(
            ["a", "b"],
            OneHotEmbedding().embed(["apple", "apricot"]),
            [{"text": "apple"}, {"text": "apricot"}],
        )
        assert len(retriever.retrieve("avocado")) == 1

    def test_store_is_exposed(self) -> None:
        retriever, store = _retriever()
        assert retriever.store is store

    def test_other_metadata_survives_onto_the_node(self) -> None:
        retriever, store = _retriever()
        store.upsert(
            ["a"],
            OneHotEmbedding().embed(["apple"]),
            [{"text": "apple", "record_id": "n1"}],
        )
        node = retriever.retrieve("apple")[0].node
        assert node.metadata == {"record_id": "n1"}


class TestErrors:
    def test_an_item_indexed_without_text_cannot_become_a_node(self) -> None:
        retriever, store = _retriever()
        store.upsert(["z"], OneHotEmbedding().embed(["zeta"]), [{"k": 1}])
        with pytest.raises(RetrievalError, match="no 'text' metadata") as exc:
            retriever.retrieve("zeta")
        assert exc.value.context["id"] == "z"

    def test_a_custom_text_key_is_honoured(self) -> None:
        retriever, store = _retriever(text_key="body")
        store.upsert(["a"], OneHotEmbedding().embed(["apple"]), [{"body": "apple"}])
        assert retriever.retrieve("apple")[0].node.text == "apple"
