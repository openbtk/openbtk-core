"""An Openbtk vector store as a ``llama_index.core`` ``BaseRetriever``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from openbtk.core.errors import RetrievalError

if TYPE_CHECKING:
    from llama_index.core.embeddings import BaseEmbedding

    from openbtk.core.base import BaseVectorStore
    from openbtk.core.schemas import SearchResult

_DEFAULT_TEXT_KEY = "text"


class OpenBTKRetriever(BaseRetriever):
    """Expose a ``BaseVectorStore`` and a LlamaIndex ``BaseEmbedding`` as a
    ``BaseRetriever``.

    Openbtk stores hold vectors and metadata, not nodes, so each text is kept
    in the metadata under ``text_key`` (``"text"`` -- the same key
    :class:`~openbtk.pipelines.rag.RAGPipeline` reads, so one index serves
    both APIs). A caller's own metadata may not use that key.

    Scores are the underlying store's own: their scale and direction (L2
    distance falls as similarity rises; inner product rises) depend on how
    the store was built, which this adapter cannot know.

    Args:
        store: The Openbtk vector store.
        embed_model: Embeds the query. Wrap an Openbtk provider with
            :class:`~openbtk.integrations.llama_index.OpenBTKEmbedding`, or
            pass any LlamaIndex ``BaseEmbedding``.
        text_key: Metadata key holding each stored item's text.
        similarity_top_k: Default number of results.

    Example:
        >>> import numpy as np
        >>> from openbtk.core.base import BaseVectorStore
        >>> from openbtk.core.schemas import SearchResult
        >>> from openbtk.integrations.llama_index import OpenBTKEmbedding
        >>> from openbtk.core.base import BaseEmbeddingProvider
        >>> class OneHot(BaseEmbeddingProvider):
        ...     sends_data_offsite = False
        ...     dimension = 4
        ...     def embed(self, texts):
        ...         out = np.zeros((len(texts), 4), dtype=np.float32)
        ...         for i, t in enumerate(texts):
        ...             out[i, (ord(t[0].lower()) - ord("a")) % 4] = 1.0
        ...         return out
        >>> class Mem(BaseVectorStore):
        ...     def __init__(self): self.rows = {}
        ...     def upsert(self, ids, vectors, metadata):
        ...         self.rows.update(zip(ids, metadata))
        ...     def query(self, vector, top_k=5, filter=None):
        ...         return [SearchResult(id=i, score=1.0, metadata=m)
        ...                 for i, m in list(self.rows.items())[:top_k]]
        ...     def delete(self, ids): pass
        >>> store = Mem()
        >>> store.upsert(["a"], np.ones((1, 4), dtype=np.float32), [{"text": "note A"}])
        >>> retriever = OpenBTKRetriever(store, OpenBTKEmbedding(provider=OneHot()))
        >>> retriever.retrieve("anything")[0].node.text
        'note A'
    """

    def __init__(
        self,
        store: BaseVectorStore,
        embed_model: BaseEmbedding,
        *,
        text_key: str = _DEFAULT_TEXT_KEY,
        similarity_top_k: int = 4,
    ) -> None:
        self._store = store
        self._embed_model = embed_model
        self._text_key = text_key
        self._similarity_top_k = similarity_top_k
        super().__init__()

    @property
    def store(self) -> BaseVectorStore:
        """The wrapped Openbtk store."""
        return self._store

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        vector = self._embed_model.get_query_embedding(query_bundle.query_str)
        results = self._store.query(
            np.asarray(vector, dtype=np.float32), top_k=self._similarity_top_k
        )
        return [self._to_node_with_score(r) for r in results]

    def _to_node_with_score(self, result: SearchResult) -> NodeWithScore:
        if self._text_key not in result.metadata:
            raise RetrievalError(
                f"Stored item {result.id!r} has no {self._text_key!r} metadata, so "
                "it cannot be returned as a node. It was likely indexed outside "
                "this adapter without its text.",
                context={"id": result.id, "text_key": self._text_key},
            )
        metadata = {k: v for k, v in result.metadata.items() if k != self._text_key}
        node = TextNode(
            id_=result.id,
            text=str(result.metadata[self._text_key]),
            metadata=metadata,
        )
        return NodeWithScore(node=node, score=result.score)
