"""Unit tests for openbtk.data.clinical_text.datasets.MeddocanDataset.

Every input is a hand-built brat file pair -- MEDDOCAN is openly downloadable
(CC BY 4.0, no DUA), but this test suite still never fetches it: fixtures are
synthetic so CI never depends on network access, and so no real (if
low-sensitivity) corpus text sits in this repository (rule 3).

Offsets in test fixtures are computed with ``str.index``, never counted by
hand -- the adapter's own doctest example shipped with an off-by-one from
hand-counting before this file existed, which is exactly the class of error
this convention avoids.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from openbtk.core.errors import DatasetError
from openbtk.data.clinical_text.datasets import (
    _MEDDOCAN_TYPE_TO_CATEGORY,
    MeddocanDataset,
)
from openbtk.deid.schemas import PHICategory

if TYPE_CHECKING:
    from pathlib import Path

_TEXT = (
    "Paciente Jane Roe vista el 03/03/1946 en Hospital Mercy, "
    "edad 45, sexo H, profesion minero, 28016 Madrid."
)


def _span(substring: str, *, text: str = _TEXT) -> tuple[int, int]:
    start = text.index(substring)
    return start, start + len(substring)


def _ann_line(
    tag_type: str, substring: str, *, text: str = _TEXT, tid: str = "T1"
) -> str:
    start, end = _span(substring, text=text)
    return f"{tid}\t{tag_type} {start} {end}\t{substring}\n"


def _write(directory: Path, stem: str, ann: str, *, text: str = _TEXT) -> None:
    (directory / f"{stem}.txt").write_text(text, encoding="utf-8")
    (directory / f"{stem}.ann").write_text(ann, encoding="utf-8")


class TestRefusesWithoutData:
    """MEDDOCAN is open (no DUA) but still never auto-fetched (rule 11,
    offline operation) -- so ``load()`` is itself a generator and must defer
    raising until iteration, the opposite design choice from the credentialed
    N2C2DeidDataset, which raises eagerly at the ``.load()`` call."""

    def test_no_path_does_not_raise_at_the_load_call(self) -> None:
        it = MeddocanDataset().load()
        assert it is not None

    def test_no_path_raises_on_first_iteration_and_names_the_source(self) -> None:
        it = MeddocanDataset().load()
        with pytest.raises(DatasetError, match="never downloads") as exc:
            next(it)
        assert "zenodo.org" in str(exc.value)
        assert exc.value.context["dataset"] == "meddocan"

    def test_missing_directory_raises_on_iteration(self, tmp_path: Path) -> None:
        it = MeddocanDataset(path=str(tmp_path / "nope")).load()
        with pytest.raises(DatasetError):
            next(it)

    def test_a_file_instead_of_a_directory_raises_on_iteration(
        self, tmp_path: Path
    ) -> None:
        f = tmp_path / "x.txt"
        f.write_text("x", encoding="utf-8")
        it = MeddocanDataset(path=str(f)).load()
        with pytest.raises(DatasetError):
            next(it)


class TestDeclaredAttributes:
    def test_requires_credentials_is_false(self) -> None:
        assert MeddocanDataset().requires_credentials is False

    def test_license_names_cc_by(self) -> None:
        assert "CC BY 4.0" in MeddocanDataset().license

    def test_name_is_nonempty(self) -> None:
        assert MeddocanDataset().name

    def test_registered_under_the_expected_key(self) -> None:
        assert MeddocanDataset.registry_key == "dataset.clinical_text.meddocan"


class TestParsing:
    def test_maps_types_to_safe_harbor_categories_with_offsets(
        self, tmp_path: Path
    ) -> None:
        ann = _ann_line("NOMBRE_SUJETO_ASISTENCIA", "Jane Roe", tid="T1") + _ann_line(
            "FECHAS", "03/03/1946", tid="T2"
        )
        _write(tmp_path, "doc1", ann)
        (doc,) = list(MeddocanDataset(path=str(tmp_path)).load())
        assert doc.document_id == "doc1"
        assert doc.text == _TEXT
        name_start, name_end = _span("Jane Roe")
        date_start, date_end = _span("03/03/1946")
        assert [(s.category, s.start, s.end) for s in doc.spans] == [
            (PHICategory.NAME, name_start, name_end),
            (PHICategory.DATE, date_start, date_end),
        ]
        assert doc.unscored_spans == 0

    def test_unscored_types_are_counted_not_dropped(self, tmp_path: Path) -> None:
        ann = (
            _ann_line("EDAD_SUJETO_ASISTENCIA", "45", tid="T1")
            + _ann_line("PROFESION", "minero", tid="T2")
            + _ann_line("HOSPITAL", "Mercy", tid="T3")
            + _ann_line("SEXO_SUJETO_ASISTENCIA", "H", tid="T4")
        )
        _write(tmp_path, "d", ann)
        (doc,) = list(MeddocanDataset(path=str(tmp_path)).load())
        assert doc.spans == []
        assert doc.unscored_spans == 4

    def test_path_may_be_given_to_load_instead_of_the_constructor(
        self, tmp_path: Path
    ) -> None:
        _write(tmp_path, "d", "")
        docs = list(MeddocanDataset().load(path=str(tmp_path)))
        assert len(docs) == 1

    def test_documents_stream_in_sorted_filename_order(self, tmp_path: Path) -> None:
        for stem in ("b", "a", "c"):
            _write(tmp_path, stem, "")
        ids = [d.document_id for d in MeddocanDataset(path=str(tmp_path)).load()]
        assert ids == ["a", "b", "c"]

    def test_background_files_without_a_matching_ann_are_skipped(
        self, tmp_path: Path
    ) -> None:
        """The MEDDOCAN background set is .txt-only (no gold spans, by
        design) -- pointing this adapter at a directory that mixes
        annotated and background files must not raise."""
        _write(tmp_path, "annotated", "")
        (tmp_path / "background_only.txt").write_text("no annotations here")
        docs = list(MeddocanDataset(path=str(tmp_path)).load())
        assert [d.document_id for d in docs] == ["annotated"]

    def test_streaming_defers_a_later_files_failure(self, tmp_path: Path) -> None:
        _write(tmp_path, "a", "")
        (tmp_path / "b.txt").write_text(_TEXT, encoding="utf-8")
        (tmp_path / "b.ann").write_text("T1\tNOT ENOUGH\n", encoding="utf-8")
        it = iter(MeddocanDataset(path=str(tmp_path)).load())
        assert next(it).document_id == "a"
        with pytest.raises(DatasetError):
            next(it)


class TestMalformedInput:
    def _load_one(self, tmp_path: Path, ann: str) -> None:
        _write(tmp_path, "bad", ann)
        list(MeddocanDataset(path=str(tmp_path)).load())

    def test_misaligned_offsets_are_refused_not_scored(self, tmp_path: Path) -> None:
        start, end = _span("Jane Roe")
        ann = f"T1\tNOMBRE_SUJETO_ASISTENCIA {start} {end}\tSomeone Else\n"
        with pytest.raises(DatasetError, match="misaligned") as exc:
            self._load_one(tmp_path, ann)
        assert exc.value.context["filename"] == "bad.txt"
        # The error names the offsets and type, never the document's text.
        assert "Jane Roe" not in str(exc.value)
        assert "Jane Roe" not in str(exc.value.context)

    def test_discontinuous_span_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="discontinuous"):
            self._load_one(
                tmp_path, "T1\tNOMBRE_SUJETO_ASISTENCIA 0 4;8 10\tJane Roe\n"
            )

    def test_non_integer_offsets_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="non-integer"):
            self._load_one(tmp_path, "T1\tFECHAS a b\ttext\n")

    def test_malformed_brat_line_is_refused(self, tmp_path: Path) -> None:
        """A T-line with no tab separator at all -- not just missing the
        trailing text field, which is valid (n2c2 accepts that too)."""
        with pytest.raises(DatasetError, match="malformed"):
            self._load_one(tmp_path, "T1 FECHAS 1 2 text with no tabs at all")

    def test_too_few_label_fields_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="malformed"):
            self._load_one(tmp_path, "T1\tFECHAS 5\ttext\n")

    def test_non_t_lines_are_skipped(self, tmp_path: Path) -> None:
        start, end = _span("Jane Roe")
        ann = (
            f"T1\tNOMBRE_SUJETO_ASISTENCIA {start} {end}\tJane Roe\n"
            "#1\tAnnotatorNotes T1\ta brat comment line\n"
        )
        _write(tmp_path, "d", ann)
        (doc,) = list(MeddocanDataset(path=str(tmp_path)).load())
        assert len(doc.spans) == 1

    def test_undecodable_text_file_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "bad.txt").write_bytes(b"\xff\xfe\x00bad")
        (tmp_path / "bad.ann").write_text("", encoding="utf-8")
        with pytest.raises(DatasetError, match="Could not read"):
            list(MeddocanDataset(path=str(tmp_path)).load())

    def test_undecodable_ann_file_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "bad.txt").write_text(_TEXT, encoding="utf-8")
        (tmp_path / "bad.ann").write_bytes(b"\xff\xfe\x00bad")
        with pytest.raises(DatasetError, match="Could not read"):
            list(MeddocanDataset(path=str(tmp_path)).load())


class TestMappingTable:
    def test_every_mapped_category_is_a_real_phi_category(self) -> None:
        assert all(
            isinstance(c, PHICategory) for c in _MEDDOCAN_TYPE_TO_CATEGORY.values()
        )

    def test_name_types_map_to_name(self) -> None:
        for typ in (
            "NOMBRE_SUJETO_ASISTENCIA",
            "NOMBRE_PERSONAL_SANITARIO",
            "FAMILIARES_SUJETO_ASISTENCIA",
        ):
            assert _MEDDOCAN_TYPE_TO_CATEGORY[typ] is PHICategory.NAME

    def test_deliberately_unscored_types_are_absent_from_the_mapping(self) -> None:
        """Age, profession, sex, facility names and 'other subject'
        references are absent on purpose (no Safe Harbor analogue, or --
        for facility names -- matching this file's existing treatment of
        n2c2's own HOSPITAL/ORGANIZATION types), not forgotten."""
        for typ in (
            "EDAD_SUJETO_ASISTENCIA",
            "PROFESION",
            "SEXO_SUJETO_ASISTENCIA",
            "OTROS_SUJETO_ASISTENCIA",
            "HOSPITAL",
            "INSTITUCION",
            "CENTRO_SALUD",
        ):
            assert typ not in _MEDDOCAN_TYPE_TO_CATEGORY


class TestProvenance:
    def test_provenance_is_serialisable(self) -> None:
        assert isinstance(MeddocanDataset().provenance().model_dump_json(), str)
