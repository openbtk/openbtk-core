"""An Openbtk clinical-text loader as a ``llama_index.core`` ``BaseReader``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from llama_index.core.readers.base import BaseReader

from openbtk.integrations.llama_index.nodes import record_to_document

if TYPE_CHECKING:
    from collections.abc import Iterable

    from llama_index.core.schema import Document

    from openbtk.core.base import BaseLoader
    from openbtk.data.clinical_text.schemas import ClinicalTextRecord


class OpenBTKReader(BaseReader):
    """Expose a clinical-text ``BaseLoader`` as a LlamaIndex ``BaseReader``.

    ``lazy_load_data`` streams one ``Document`` per record as the wrapped
    loader yields it (ADR-0004) -- call it directly for a corpus too large to
    hold in memory. ``load_data`` (LlamaIndex's own synchronous, list-based
    API) is inherited unchanged from ``BaseReader`` and materialises the
    result; that materialisation is LlamaIndex's own contract, not something
    this adapter adds.

    Args:
        loader: The loader to wrap.

    Example:
        >>> from collections.abc import Iterator
        >>> from openbtk.core.base import BaseLoader
        >>> from openbtk.data.clinical_text.schemas import ClinicalTextRecord
        >>> class OneNote(BaseLoader):
        ...     def load(self, source: str) -> Iterator[ClinicalTextRecord]:
        ...         yield ClinicalTextRecord(record_id="n1", source="demo", text=source)
        >>> docs = OpenBTKReader(OneNote()).load_data("Plan: rest.")
        >>> docs[0].text
        'Plan: rest.'
    """

    def __init__(self, loader: BaseLoader[Any, ClinicalTextRecord]) -> None:
        self._loader = loader

    @property
    def loader(self) -> BaseLoader[Any, ClinicalTextRecord]:
        """The wrapped Openbtk loader."""
        return self._loader

    def lazy_load_data(self, source: Any, **load_kwargs: Any) -> Iterable[Document]:  # noqa: ARG002 -- BaseReader's signature
        for record in self._loader.load(source):
            yield record_to_document(record)
