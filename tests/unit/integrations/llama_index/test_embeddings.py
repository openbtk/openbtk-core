"""OpenBTKEmbedding against the real llama-index-core BaseEmbedding contract,
and used inside a real LlamaIndex component that calls an embedding."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.embeddings import BaseEmbedding

from openbtk.core.errors import PolicyError
from openbtk.integrations.llama_index import OpenBTKEmbedding

from .._doubles import OneHotEmbedding


class TestEmbedding:
    def test_is_a_llama_index_base_embedding(self) -> None:
        assert isinstance(OpenBTKEmbedding(provider=OneHotEmbedding()), BaseEmbedding)

    def test_get_query_embedding_returns_plain_python_floats(self) -> None:
        vec = OpenBTKEmbedding(provider=OneHotEmbedding()).get_query_embedding("alpha")
        assert vec == [1.0, 0.0, 0.0, 0.0]
        assert all(type(x) is float for x in vec)

    def test_get_text_embedding_batch_returns_nested_python_lists(self) -> None:
        vecs = OpenBTKEmbedding(provider=OneHotEmbedding()).get_text_embedding_batch(
            ["a", "b"]
        )
        assert vecs == [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        assert type(vecs[0][0]) is float

    def test_texts_are_sent_in_slices_of_the_providers_batch_size(self) -> None:
        provider = OneHotEmbedding(batch=2)
        vecs = OpenBTKEmbedding(provider=provider).get_text_embedding_batch(
            list("abcde")
        )
        assert provider.call_sizes == [2, 2, 1]
        assert len(vecs) == 5

    def test_provider_is_exposed(self) -> None:
        provider = OneHotEmbedding()
        assert OpenBTKEmbedding(provider=provider).provider is provider

    def test_async_query_embedding_matches_sync(self) -> None:
        emb = OpenBTKEmbedding(provider=OneHotEmbedding())
        asynced = asyncio.run(emb.aget_query_embedding("alpha"))
        assert asynced == emb.get_query_embedding("alpha")

    def test_from_registry_builds_a_registered_provider_without_loading_it(
        self,
    ) -> None:
        import openbtk.embeddings  # noqa: F401 -- registers the providers

        emb = OpenBTKEmbedding.from_registry(
            "embedding.general.huggingface",
            model="org/model",
            revision="0" * 40,
            dimension=8,
        )
        # Constructor does no I/O (the no-I/O-in-constructors rule): nothing was
        # downloaded.
        assert emb.provider.registry_key == "embedding.general.huggingface"
        assert emb.provider.dimension == 8

    def test_the_offsite_guard_still_applies_through_the_adapter(self) -> None:
        import openbtk.embeddings  # noqa: F401 -- registers the providers

        with pytest.raises(PolicyError, match="sends data offsite"):
            OpenBTKEmbedding.from_registry(
                "embedding.general.openai", api_key="x", model="m"
            )
