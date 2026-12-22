"""LlamaIndex interoperability adapter.

``llama-index-core`` ships unconditionally with ``pip install openbtk``
(ADR-0010), but this remains the ONLY package in Openbtk permitted to
*import* LlamaIndex, enforced by an import-linter contract (ADR-0011) --
confinement is an architectural property, not an installation one. Importing
this module without ``llama_index.core`` importable (a broken environment)
raises ``MissingDependencyError``; nothing else in Openbtk is affected, and
the rest of the suite runs without it.

* ``OpenBTKEmbedding`` -- an embedding provider as ``BaseEmbedding``
* ``OpenBTKLLM`` -- an LLM provider as ``CustomLLM``
* ``OpenBTKReader`` -- a clinical-text loader as ``BaseReader``
* ``OpenBTKNodeParser`` -- a chunker as ``NodeParser``
* ``OpenBTKRetriever`` -- a vector store as ``BaseRetriever``
* ``chunk_to_node`` / ``node_to_chunk`` -- chunks <-> ``TextNode``
* ``record_to_document`` / ``document_to_record`` -- records <-> ``Document``
"""

from __future__ import annotations

from openbtk.core._lazy import require

require("llama_index.core", extra="llama_index")

from openbtk.integrations.llama_index.embeddings import OpenBTKEmbedding  # noqa: E402
from openbtk.integrations.llama_index.llms import OpenBTKLLM  # noqa: E402
from openbtk.integrations.llama_index.node_parser import OpenBTKNodeParser  # noqa: E402
from openbtk.integrations.llama_index.nodes import (  # noqa: E402
    chunk_to_node,
    document_to_record,
    node_to_chunk,
    record_to_document,
)
from openbtk.integrations.llama_index.readers import OpenBTKReader  # noqa: E402
from openbtk.integrations.llama_index.retrievers import OpenBTKRetriever  # noqa: E402

__all__ = [
    "OpenBTKEmbedding",
    "OpenBTKLLM",
    "OpenBTKNodeParser",
    "OpenBTKReader",
    "OpenBTKRetriever",
    "chunk_to_node",
    "document_to_record",
    "node_to_chunk",
    "record_to_document",
]
