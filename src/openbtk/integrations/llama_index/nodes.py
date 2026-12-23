"""``ClinicalTextChunk`` <-> ``llama_index.core.schema.TextNode``.

The conversion is lossless in both directions for every field a chunk has, so
a chunk can be handed to a LlamaIndex pipeline and recovered afterwards. The
chunk's own fields live under the reserved metadata keys below (except
``record_id``, ``span.start`` and ``span.end``, which map onto ``TextNode``'s
own native ``id_``/``start_char_idx``/``end_char_idx`` fields); anything the
chunk already carries in ``metadata`` is preserved alongside them, and a chunk
whose ``metadata`` collides with a reserved key is *refused* rather than
silently overwritten.

``TextNode.text`` is the chunk text, exactly as-is. This adapter does not
de-identify anything: hand it chunks from a de-identified record, or the PHI
in them travels into whatever LlamaIndex component receives the node.

``node_to_chunk`` never invents a token count. ``ClinicalTextChunk`` requires
an exact subword count, and a node that did not come from a chunk has none --
so the caller supplies a real ``token_counter`` or the conversion fails.
Whitespace-splitting "to get a number" is the anti-pattern the project's
rules name.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from llama_index.core.schema import Document, TextNode

from openbtk.core.errors import ProcessingError
from openbtk.core.schemas import LinkedEntity, TextSpan
from openbtk.data.clinical_text.schemas import ClinicalTextChunk, ClinicalTextRecord
from openbtk.deid.schemas import DeidStatus

if TYPE_CHECKING:
    from collections.abc import Callable

_RECORD_ID = "record_id"
_SECTION = "section"
# A metadata key name, not a credential (bandit B105 matches "token" in the name).
_TOKEN_COUNT = "token_count"  # nosec B105
_ENTITIES = "entities"

_RESERVED = frozenset({_RECORD_ID, _SECTION, _TOKEN_COUNT, _ENTITIES})


def chunk_to_node(chunk: ClinicalTextChunk) -> TextNode:
    """Convert a chunk to a LlamaIndex ``TextNode``.

    Raises:
        ProcessingError: If ``chunk.metadata`` uses a key this adapter
            reserves (``record_id``, ``section``, ``token_count``,
            ``entities``).

    Example:
        >>> from openbtk.core.schemas import TextSpan
        >>> chunk = ClinicalTextChunk(
        ...     chunk_id="n1:0", record_id="n1", text="Plan: rest.",
        ...     span=TextSpan(start=0, end=11, label="chunk", confidence=1.0),
        ...     token_count=4,
        ... )
        >>> node = chunk_to_node(chunk)
        >>> node.text, node.id_, node.metadata["record_id"]
        ('Plan: rest.', 'n1:0', 'n1')
    """
    clash = sorted(_RESERVED & chunk.metadata.keys())
    if clash:
        raise ProcessingError(
            "ClinicalTextChunk.metadata uses keys reserved by the LlamaIndex "
            f"adapter: {clash}. Rename them before converting.",
            context={"chunk_id": chunk.chunk_id, "reserved_keys": clash},
        )
    metadata: dict[str, Any] = dict(chunk.metadata)
    metadata[_RECORD_ID] = chunk.record_id
    metadata[_TOKEN_COUNT] = chunk.token_count
    if chunk.section is not None:
        metadata[_SECTION] = chunk.section
    if chunk.entities:
        metadata[_ENTITIES] = [e.model_dump(mode="json") for e in chunk.entities]
    return TextNode(
        id_=chunk.chunk_id,
        text=chunk.text,
        start_char_idx=chunk.span.start,
        end_char_idx=chunk.span.end,
        metadata=metadata,
    )


def node_to_chunk(
    node: TextNode,
    *,
    record_id: str | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> ClinicalTextChunk:
    """Convert a ``TextNode`` back to a chunk.

    A ``TextNode`` produced by :func:`chunk_to_node` round-trips exactly. For
    any other node, ``record_id`` and ``token_counter`` fill in what the node
    cannot say; the span falls back to the whole text when the node carries
    no ``start_char_idx``/``end_char_idx``.

    Args:
        node: The node to convert.
        record_id: Overrides/fills ``metadata["record_id"]``.
        token_counter: Returns the exact subword count of a text. Required
            unless the node carries ``metadata["token_count"]``.

    Raises:
        ProcessingError: If the record id or token count cannot be
            determined, or the metadata is not valid for a chunk.
    """
    meta = dict(node.metadata)
    ctx: dict[str, Any] = {"node_id": node.id_}

    resolved_record = record_id if record_id is not None else meta.pop(_RECORD_ID, None)
    meta.pop(_RECORD_ID, None)
    if not resolved_record:
        raise ProcessingError(
            "Cannot build a chunk: pass record_id= or set metadata['record_id'].",
            context=ctx,
        )
    token_count = meta.pop(_TOKEN_COUNT, None)
    if token_count is None:
        if token_counter is None:
            raise ProcessingError(
                "Cannot build a chunk: the node has no metadata['token_count'] "
                "and no token_counter was given. ClinicalTextChunk needs an exact "
                "subword count; it is never estimated.",
                context=ctx,
            )
        token_count = token_counter(node.text)

    text = node.text
    start = node.start_char_idx if node.start_char_idx is not None else 0
    end = node.end_char_idx if node.end_char_idx is not None else len(text)
    section = meta.pop(_SECTION, None)
    entities = [LinkedEntity.model_validate(e) for e in meta.pop(_ENTITIES, [])]
    try:
        return ClinicalTextChunk(
            chunk_id=str(node.id_),
            record_id=str(resolved_record),
            text=text,
            span=TextSpan(start=start, end=end, label="chunk", confidence=1.0),
            section=section,
            token_count=token_count,
            entities=entities,
            metadata=meta,
        )
    except ValueError as e:
        raise ProcessingError(
            f"Node is not a valid chunk: {type(e).__name__}.", context=ctx
        ) from e


_SOURCE = "source"
_NOTE_TYPE = "note_type"
_PATIENT_REF = "patient_ref"
_ENCOUNTER_REF = "encounter_ref"
_TIMESTAMP = "timestamp"
_DEID_STATUS = "deid_status"
_SECTIONS = "sections"

_RECORD_RESERVED = frozenset(
    {
        _SOURCE,
        _NOTE_TYPE,
        _PATIENT_REF,
        _ENCOUNTER_REF,
        _TIMESTAMP,
        _DEID_STATUS,
        _SECTIONS,
    }
)
_UNSET_SOURCE = "llama_index"


def record_to_document(record: ClinicalTextRecord) -> Document:
    """Convert a ``ClinicalTextRecord`` to a LlamaIndex ``Document``.

    Raises:
        ProcessingError: If ``record.metadata`` uses a key this adapter
            reserves (``source``, ``note_type``, ``patient_ref``,
            ``encounter_ref``, ``timestamp``, ``deid_status``, ``sections``).

    Example:
        >>> record = ClinicalTextRecord(
        ...     record_id="n1", source="synthea", text="Plan: rest.",
        ... )
        >>> doc = record_to_document(record)
        >>> doc.text, doc.doc_id, doc.metadata["source"]
        ('Plan: rest.', 'n1', 'synthea')
    """
    clash = sorted(_RECORD_RESERVED & record.metadata.keys())
    if clash:
        raise ProcessingError(
            "ClinicalTextRecord.metadata uses keys reserved by the LlamaIndex "
            f"adapter: {clash}. Rename them before converting.",
            context={"record_id": record.record_id, "reserved_keys": clash},
        )
    metadata: dict[str, Any] = dict(record.metadata)
    metadata[_SOURCE] = record.source
    metadata[_DEID_STATUS] = record.deid_status.value
    if record.note_type is not None:
        metadata[_NOTE_TYPE] = record.note_type
    if record.patient_ref is not None:
        metadata[_PATIENT_REF] = record.patient_ref
    if record.encounter_ref is not None:
        metadata[_ENCOUNTER_REF] = record.encounter_ref
    if record.timestamp is not None:
        metadata[_TIMESTAMP] = record.timestamp.isoformat()
    if record.sections is not None:
        metadata[_SECTIONS] = {
            k: v.model_dump(mode="json") for k, v in record.sections.items()
        }
    return Document(doc_id=record.record_id, text=record.text, metadata=metadata)


def document_to_record(
    document: Document,
    *,
    source: str | None = None,
) -> ClinicalTextRecord:
    """Convert a ``Document`` back to a ``ClinicalTextRecord``.

    A ``Document`` produced by :func:`record_to_document` round-trips
    exactly. For any other Document, ``source`` fills in what the Document
    cannot say, defaulting to ``"llama_index"`` when neither is given --
    unlike a chunk's token count, a record's source is not safety-critical,
    so this adapter does not refuse the conversion over it.

    Raises:
        ProcessingError: If the metadata is not valid for a record.
    """
    meta = dict(document.metadata)
    ctx: dict[str, Any] = {"document_id": document.doc_id}
    resolved_source = source if source is not None else meta.pop(_SOURCE, _UNSET_SOURCE)
    meta.pop(_SOURCE, None)
    note_type = meta.pop(_NOTE_TYPE, None)
    patient_ref = meta.pop(_PATIENT_REF, None)
    encounter_ref = meta.pop(_ENCOUNTER_REF, None)
    timestamp_raw = meta.pop(_TIMESTAMP, None)
    timestamp = datetime.fromisoformat(timestamp_raw) if timestamp_raw else None
    deid_raw = meta.pop(_DEID_STATUS, None)
    deid_status = DeidStatus(deid_raw) if deid_raw is not None else DeidStatus.UNKNOWN
    sections_raw = meta.pop(_SECTIONS, None)
    sections = (
        {k: TextSpan.model_validate(v) for k, v in sections_raw.items()}
        if sections_raw is not None
        else None
    )
    try:
        return ClinicalTextRecord(
            record_id=str(document.doc_id),
            source=str(resolved_source),
            text=document.text,
            note_type=note_type,
            sections=sections,
            patient_ref=patient_ref,
            encounter_ref=encounter_ref,
            timestamp=timestamp,
            deid_status=deid_status,
            metadata=meta,
        )
    except ValueError as e:
        raise ProcessingError(
            f"Document is not a valid record: {type(e).__name__}.", context=ctx
        ) from e
