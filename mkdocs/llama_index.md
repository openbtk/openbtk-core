---
description: "Use openbtk with LlamaIndex: embeddings, an LLM, a reader, a node parser and a retriever over a clinical-text pipeline."
---

# LlamaIndex

Openbtk does not depend on LlamaIndex and does not fork it (ADR-0011).
Interoperation goes through `openbtk.integrations.llama_index`, which is the
only package in Openbtk allowed to import LlamaIndex -- that confinement is
an architectural property, enforced by an import-linter contract, not an
installation one. `llama-index-core` ships unconditionally with:

```bash
pip install openbtk  # embeddings, LLM, reader, node parser and retriever
```

If `llama-index-core` is ever missing from an environment that should have
it (a broken or manually trimmed install), importing the adapter raises a
`MissingDependencyError` pointing at reinstalling openbtk, and nothing else
in Openbtk is affected. CI checks both halves: the adapter is tested against
the real `llama-index-core`, and the rest of the suite is proven to never
import it (`test-no-llama-index` installs everything, then explicitly
uninstalls it to construct that state).

| Openbtk | LlamaIndex | Notes |
|---|---|---|
| `BaseEmbeddingProvider` | `BaseEmbedding` (`OpenBTKEmbedding`) | batches by the provider's own `batch_size` |
| `BaseLLMProvider` | `CustomLLM` (`OpenBTKLLM`) | system/user/assistant text only; `chat()` is overridden directly |
| `BaseLoader` | `BaseReader` (`OpenBTKReader`) | `lazy_load_data` streams one `Document` per record |
| `BaseChunker` | `NodeParser` (`OpenBTKNodeParser`) | each input node becomes a record, chunked into child nodes |
| `BaseVectorStore` + a LlamaIndex embedding | `BaseRetriever` (`OpenBTKRetriever`) | scores are the store's own |
| `ClinicalTextChunk` | `TextNode` | lossless round trip (`chunk_to_node` / `node_to_chunk`) |
| `ClinicalTextRecord` | `Document` | lossless round trip (`record_to_document` / `document_to_record`) |

!!! warning "De-identify before you hand data to LlamaIndex"
    The adapter converts; it does not de-identify. A `Document` or `TextNode`
    carries the text exactly as it is. Convert records or chunks from an
    already de-identified pipeline run.

## Chunks and nodes

```python
from openbtk.core.schemas import TextSpan
from openbtk.data.clinical_text.schemas import ClinicalTextChunk
from openbtk.integrations.llama_index import chunk_to_node, node_to_chunk

chunk = ClinicalTextChunk(
    chunk_id="note-1:0",
    record_id="note-1",
    text="Plan: rest and fluids.",
    span=TextSpan(start=0, end=22, label="chunk", confidence=1.0),
    token_count=6,
)
node = chunk_to_node(chunk)
assert node.text == chunk.text
assert node_to_chunk(node) == chunk  # nothing is lost
```

A `TextNode` that did not come from a chunk has no exact token count, and
Openbtk will not guess one: pass `token_counter=` (a real tokenizer's count)
to `node_to_chunk`, or the conversion raises.

## A reader over an Openbtk loader

```python
from collections.abc import Iterator

from openbtk.core.base import BaseLoader
from openbtk.data.clinical_text.schemas import ClinicalTextRecord
from openbtk.integrations.llama_index import OpenBTKReader


class OneNote(BaseLoader):
    """A stand-in for a real loader (PlainTextLoader, JSONLLoader, ...)."""

    def load(self, source: str) -> Iterator[ClinicalTextRecord]:
        yield ClinicalTextRecord(record_id="n1", source="demo", text=source)


reader = OpenBTKReader(OneNote())
documents = reader.load_data("Plan: rest and fluids.")
assert documents[0].text == "Plan: rest and fluids."
```

## A node parser over an Openbtk chunker

```python
from collections.abc import Iterator

from llama_index.core.schema import Document

from openbtk.core.base import BaseChunker
from openbtk.core.schemas import TextSpan
from openbtk.data.clinical_text.schemas import ClinicalTextChunk, ClinicalTextRecord
from openbtk.integrations.llama_index import OpenBTKNodeParser


class WholeNote(BaseChunker):
    """A stand-in for a real chunker (FixedTokenChunker, SectionAwareChunker, ...)."""

    def chunk(self, record: ClinicalTextRecord) -> Iterator[ClinicalTextChunk]:
        span = TextSpan(start=0, end=len(record.text), label="chunk", confidence=1.0)
        yield ClinicalTextChunk(
            chunk_id=f"{record.record_id}:0",
            record_id=record.record_id,
            text=record.text,
            span=span,
            token_count=max(1, len(record.text.split())),
        )


parser = OpenBTKNodeParser(chunker=WholeNote())
nodes = parser.get_nodes_from_documents([Document(text="Plan: rest.", doc_id="n1")])
assert nodes[0].text == "Plan: rest."
```

## A retriever LlamaIndex can search

Openbtk stores hold vectors and metadata, so the adapter keeps each text in
the metadata under `"text"` — the same key `RAGPipeline` reads. The two
classes below are tiny stand-ins so the example runs without downloading a
model; substitute a real provider and a FAISS/Chroma/Qdrant store.

```python
import numpy as np

from openbtk.core.base import BaseEmbeddingProvider, BaseVectorStore
from openbtk.core.schemas import SearchResult
from openbtk.integrations.llama_index import OpenBTKEmbedding, OpenBTKRetriever


class LetterEmbedding(BaseEmbeddingProvider):
    """One-hot on the first letter -- a stand-in for a real model."""

    sends_data_offsite = False
    dimension = 4

    def embed(self, texts):
        out = np.zeros((len(texts), 4), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i, (ord(text[0].lower()) - ord("a")) % 4] = 1.0
        return out


class ListStore(BaseVectorStore):
    """Exact search over a dict -- a stand-in for FAISS/Chroma/Qdrant."""

    def __init__(self):
        self.rows = {}

    def upsert(self, ids, vectors, metadata):
        for i, v, m in zip(ids, vectors, metadata):
            self.rows[i] = (v, m)

    def query(self, vector, top_k=5, filter=None):
        hits = sorted(self.rows.items(), key=lambda kv: -float(kv[1][0] @ vector))
        return [
            SearchResult(id=i, score=float(v @ vector), metadata=m)
            for i, (v, m) in hits[:top_k]
        ]

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i, None)


store = ListStore()
store.upsert(
    ["a", "b"],
    LetterEmbedding().embed(["apple pie", "banana bread"]),
    [{"text": "apple pie"}, {"text": "banana bread"}],
)
retriever = OpenBTKRetriever(store, OpenBTKEmbedding(provider=LetterEmbedding()))
assert retriever.retrieve("avocado")[0].node.text == "apple pie"
```

## Limits worth knowing

* `OpenBTKLLM.chat()` is overridden directly rather than built out of
  `complete()`, for fidelity to the provider's own multi-turn handling --
  the same choice the LangChain adapter makes for `_generate`.
* `OpenBTKRetriever`'s scores are the underlying store's own: their scale and
  direction depend on how the store was built, which the adapter cannot know.
* Wrapping a provider does not change where its data goes. An offsite
  provider built through `OpenBTKEmbedding.from_registry` is still refused
  unless the policy allows it.
