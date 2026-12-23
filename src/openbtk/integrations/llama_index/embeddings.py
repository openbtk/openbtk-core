"""An Openbtk embedding provider as a ``llama_index.core`` ``BaseEmbedding``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from llama_index.core.embeddings import BaseEmbedding

from openbtk.core.base import BaseEmbeddingProvider  # noqa: TC001 -- pydantic field type

if TYPE_CHECKING:
    from llama_index.core.base.embeddings.base import Embedding

    from openbtk.core.config import PolicyConfig


class OpenBTKEmbedding(BaseEmbedding):
    """Expose a ``BaseEmbeddingProvider`` to LlamaIndex.

    Texts are embedded in slices of the provider's own ``batch_size`` so a
    long list is never sent as one oversized request. The provider's
    ``sends_data_offsite`` flag is unchanged by wrapping: an offsite provider
    stays offsite, and a local-only policy is enforced where the provider is
    constructed -- see :meth:`from_registry`.

    LlamaIndex's ``BaseEmbedding`` requires async methods; none of this
    wrapper's work is I/O-bound beyond what the underlying provider already
    does synchronously, so the async path simply calls the sync one rather
    than pretending to overlap work the provider does not support.

    Construct it with ``provider=`` -- the ``BaseEmbeddingProvider`` to wrap (a
    pydantic field, as every LlamaIndex embedding's parameters are).

    Example:
        >>> import numpy as np
        >>> from openbtk.core.base import BaseEmbeddingProvider
        >>> class Fixed(BaseEmbeddingProvider):
        ...     sends_data_offsite = False
        ...     dimension = 2
        ...     def embed(self, texts):
        ...         return np.ones((len(texts), 2), dtype=np.float32)
        >>> OpenBTKEmbedding(provider=Fixed()).get_query_embedding("hello")
        [1.0, 1.0]
    """

    provider: BaseEmbeddingProvider

    @classmethod
    def class_name(cls) -> str:
        return "OpenBTKEmbedding"

    @classmethod
    def from_registry(
        cls, key: str, *, policy: PolicyConfig | None = None, **params: Any
    ) -> OpenBTKEmbedding:
        """Build the provider registered under ``key`` and wrap it.

        ``policy`` is forwarded to the registry, which refuses an offsite
        provider unless ``policy.allow_offsite_providers`` is true -- wrapping
        a provider for LlamaIndex does not bypass the local-only guard.

        Raises:
            PolicyError: If the provider sends data offsite and ``policy``
                does not allow it.
        """
        from openbtk.core.registry import EMBEDDING_REGISTRY

        return cls(provider=EMBEDDING_REGISTRY.create(key, policy=policy, **params))

    def _get_query_embedding(self, query: str) -> Embedding:
        return [float(x) for x in self.provider.embed_one(query)]

    def _get_text_embedding(self, text: str) -> Embedding:
        return [float(x) for x in self.provider.embed_one(text)]

    def _get_text_embeddings(self, texts: list[str]) -> list[Embedding]:
        vectors: list[Embedding] = []
        step = max(1, self.provider.batch_size)
        for i in range(0, len(texts), step):
            batch = self.provider.embed(texts[i : i + step])
            vectors.extend(batch.astype("float64").tolist())
        return vectors

    async def _aget_query_embedding(self, query: str) -> Embedding:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> Embedding:
        return self._get_text_embedding(text)
