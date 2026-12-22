"""An Openbtk chunker as a ``llama_index.core`` ``NodeParser``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from llama_index.core.node_parser import NodeParser
from llama_index.core.schema import BaseNode, NodeRelationship, TextNode

from openbtk.core.base import BaseChunker  # noqa: TC001 -- pydantic field type
from openbtk.data.clinical_text.schemas import ClinicalTextChunk, ClinicalTextRecord
from openbtk.deid.schemas import DeidStatus
from openbtk.integrations.llama_index.nodes import chunk_to_node

if TYPE_CHECKING:
    from collections.abc import Sequence

_UNSET_SOURCE = "llama_index"


def _record_from_node(node: BaseNode) -> ClinicalTextRecord:
    """Reconstruct a minimal record from an arbitrary input node.

    A node that did not come from Openbtk has no ``ClinicalTextRecord`` of
    its own; this fills in what the node cannot say rather than guessing at
    PHI-bearing fields it never had.
    """
    meta = node.metadata
    deid_raw = meta.get("deid_status")
    return ClinicalTextRecord(
        record_id=str(node.node_id),
        source=str(meta.get("source", _UNSET_SOURCE)),
        text=node.get_content(),
        patient_ref=meta.get("patient_ref"),
        encounter_ref=meta.get("encounter_ref"),
        deid_status=(
            DeidStatus(deid_raw) if deid_raw is not None else DeidStatus.UNKNOWN
        ),
    )


class OpenBTKNodeParser(NodeParser):
    """Expose a clinical-text ``BaseChunker`` as a LlamaIndex ``NodeParser``.

    Each input node is treated as one record: text and identity are pulled
    from the node (see :func:`_record_from_node`), chunked by the wrapped
    chunker, and each resulting ``ClinicalTextChunk`` becomes a ``TextNode``
    with a ``NodeRelationship.SOURCE`` link back to the node it came from.
    This does not de-identify anything -- de-identify records before handing
    them to this parser, same as every other adapter in this package.

    Construct it with ``chunker=`` -- the ``BaseChunker`` to wrap (a pydantic
    field, as every LlamaIndex transform's parameters are).

    Example:
        >>> from collections.abc import Iterator
        >>> from openbtk.core.base import BaseChunker
        >>> from openbtk.core.schemas import TextSpan
        >>> class WholeNote(BaseChunker):
        ...     def chunk(
        ...         self, record: ClinicalTextRecord
        ...     ) -> Iterator[ClinicalTextChunk]:
        ...         span = TextSpan(
        ...             start=0, end=len(record.text), label="chunk", confidence=1.0
        ...         )
        ...         yield ClinicalTextChunk(
        ...             chunk_id=f"{record.record_id}:0", record_id=record.record_id,
        ...             text=record.text, span=span,
        ...             token_count=max(1, len(record.text.split())),
        ...         )
        >>> from llama_index.core.schema import Document
        >>> nodes = OpenBTKNodeParser(chunker=WholeNote()).get_nodes_from_documents(
        ...     [Document(text="Plan: rest.", doc_id="n1")]
        ... )
        >>> nodes[0].text
        'Plan: rest.'
    """

    chunker: BaseChunker[ClinicalTextRecord, ClinicalTextChunk]

    @classmethod
    def class_name(cls) -> str:
        return "OpenBTKNodeParser"

    def _parse_nodes(
        self,
        nodes: Sequence[BaseNode],
        show_progress: bool = False,  # noqa: ARG002 -- LlamaIndex's signature
        **kwargs: Any,  # noqa: ARG002 -- LlamaIndex's signature
    ) -> list[BaseNode]:
        out: list[BaseNode] = []
        for node in nodes:
            record = _record_from_node(node)
            source_info = node.as_related_node_info()
            for chunk in self.chunker.chunk(record):
                child: TextNode = chunk_to_node(chunk)
                child.relationships[NodeRelationship.SOURCE] = source_info
                out.append(child)
        return out
