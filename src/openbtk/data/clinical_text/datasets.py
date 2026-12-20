"""Credentialed clinical-text dataset adapters (docs/05_DATA_MODALITY_SPEC.md
section 1.5).

``N2C2DeidDataset`` reads the i2b2/n2c2 2014 de-identification challenge
corpus from a directory the user already has -- and **never downloads
anything**. That data is released only under a Data Use Agreement; an adapter
that fetched it, or fell back to a substitute when it was absent, would be
exactly the "auto-download of restricted data" section 1.5 forbids. With no
path (or a path that is not a directory) ``load`` raises ``DatasetError``
naming the registration page.

**Format, disclosed with its verification status.** Each ``*.xml`` file is an
``<deIdi2b2>`` document: a ``<TEXT>`` element (CDATA) and a ``<TAGS>`` element
whose children -- ``NAME``, ``LOCATION``, ``DATE``, ``CONTACT``, ``ID``,
``AGE``, ``PROFESSION`` -- each carry ``start``, ``end``, ``text`` and
``TYPE`` attributes. This parser was written from the published annotation
scheme and has **not** been run against the real (DUA-restricted) corpus,
which this project's development environment does not have; it is exercised
against hand-built files in that shape. Two things protect against a silent
misreading of real data:

* every tag's ``text`` attribute is checked against ``TEXT[start:end]``; a
  mismatch (wrong offset convention, or line-ending normalisation by the XML
  parser shifting offsets) raises ``DatasetError`` naming the file rather than
  scoring misaligned spans;
* an element/``TYPE`` pair outside the mapping below is *counted* in
  ``LabelledDocument.unscored_spans``, never dropped silently.

**Mapping to Safe Harbor** (``PHICategory``): ``PROFESSION`` and ``AGE`` (Safe
Harbor covers only ages over 89), and the ``HOSPITAL``/``ORGANIZATION``
location types (an organisation is not a Safe Harbor identifier), have no
category and are unscored. Everything else maps as in ``_TAG_TO_CATEGORY``.

``MeddocanDataset`` reads the MEDDOCAN corpus (ADR-0009: the openly licensed
corpus that discharges the v1.0 benchmark gate while i2b2/n2c2 registration
stays closed) from a directory the user has already downloaded and
extracted -- CC BY 4.0 and unregistered, but still **never auto-fetched**:
downloading it on a bare ``.load()`` call would be silent network I/O hidden
inside what looks like a pure function (rule 11), and would make an
offline CI run depend on Zenodo being reachable. ``load`` is itself a
generator (``yield from`` in its own body) specifically so that calling it
with no ``path`` returns a valid iterator without raising -- the
``DatasetError`` naming where to download it fires lazily, on first
iteration, exactly the way a missing/empty source behaves for any other
loader in this codebase, rather than needing a special case in the shared
dataset contract suite (``tests/contract/test_dataset_contract.py``) for
"open licence, but still needs a local path".

Format: BRAT standoff (``<id>.txt`` + ``<id>.ann`` pairs). Offsets were
verified directly against the downloaded corpus (not merely read from
documentation) to be 0-indexed character offsets with an exclusive end --
plain ``text[start:end]`` -- and this is checked per annotation the same way
``N2C2DeidDataset`` checks its own, for the same reason: refuse rather than
silently mis-score a wrong offset convention. The 8-category parent grouping
and 29-type schema in ``_MEDDOCAN_TYPE_TO_CATEGORY`` were read from the
official evaluation script's source
(``PlanTL-GOB-ES/MEDDOCAN-Evaluation-Script``, ``tags.py``), not reconstructed
from the overview paper's PDF table -- an earlier attempt at the latter
mis-placed one type (``FAMILIARES_SUJETO_ASISTENCIA``) and was caught only by
cross-checking the executable source.

**Mapping to Safe Harbor is this project's own construction** (no MEDDOCAN
document states a HIPAA crosswalk) and follows ``N2C2DeidDataset``'s own
precedent for internal consistency: age and profession are unscored (Safe
Harbor's age identifier covers only >89, and has no profession category at
all), as are facility/institution names (``HOSPITAL``, ``INSTITUCION``,
``CENTRO_SALUD`` -- an organisation is not a Safe Harbor identifier, matching
how this file already treats n2c2's own ``HOSPITAL``/``ORGANIZATION`` types),
and ``SEXO_SUJETO_ASISTENCIA`` / ``OTROS_SUJETO_ASISTENCIA`` have no Safe
Harbor analogue at all. Unmapped types are counted in
``LabelledDocument.unscored_spans``, never dropped silently -- for MEDDOCAN
this is a substantial fraction of the corpus (roughly a quarter of all
annotations), and a published report must say so plainly rather than let a
reader assume every annotation was scored.

A published MEDDOCAN number is a **Spanish** de-identification result. It
must never be presented as, or silently aggregated into, an English
de-identification accuracy claim -- see ADR-0009 and ``mkdocs/benchmarks.md``.
"""

from __future__ import annotations

# Bandit B405/B314 (stdlib XML on untrusted input) are suppressed here and at the
# parse call: _parse_document refuses any DOCTYPE/ENTITY first, which is the input
# stdlib ElementTree is unsafe on (entity expansion), so defusedxml -- a seventh
# core dependency -- would add nothing.
import xml.etree.ElementTree as ET  # nosec B405
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openbtk.core.base import BaseDatasetAdapter
from openbtk.core.errors import DatasetError
from openbtk.core.logging import get_logger
from openbtk.core.registry import DATASET_REGISTRY
from openbtk.deid.labelled import LabelledDocument, LabelledSpan
from openbtk.deid.schemas import PHICategory

if TYPE_CHECKING:
    from collections.abc import Iterator

log = get_logger(__name__)

_REGISTRATION_URL = "https://portal.dbmi.hms.harvard.edu/projects/n2c2-nlp/"

# (element name, TYPE attribute) -> Safe Harbor category. A pair absent from
# this table is counted as unscored, never guessed at.
_TAG_TO_CATEGORY: dict[tuple[str, str], PHICategory] = {
    ("NAME", "PATIENT"): PHICategory.NAME,
    ("NAME", "DOCTOR"): PHICategory.NAME,
    ("NAME", "USERNAME"): PHICategory.NAME,
    ("LOCATION", "STREET"): PHICategory.GEOGRAPHIC_SUBDIVISION,
    ("LOCATION", "CITY"): PHICategory.GEOGRAPHIC_SUBDIVISION,
    ("LOCATION", "STATE"): PHICategory.GEOGRAPHIC_SUBDIVISION,
    ("LOCATION", "COUNTRY"): PHICategory.GEOGRAPHIC_SUBDIVISION,
    ("LOCATION", "ZIP"): PHICategory.GEOGRAPHIC_SUBDIVISION,
    ("LOCATION", "OTHER"): PHICategory.GEOGRAPHIC_SUBDIVISION,
    ("DATE", "DATE"): PHICategory.DATE,
    ("CONTACT", "PHONE"): PHICategory.PHONE_NUMBER,
    ("CONTACT", "FAX"): PHICategory.FAX_NUMBER,
    ("CONTACT", "EMAIL"): PHICategory.EMAIL,
    ("CONTACT", "URL"): PHICategory.URL,
    ("CONTACT", "IPADDRESS"): PHICategory.IP_ADDRESS,
    ("ID", "MEDICALRECORD"): PHICategory.MEDICAL_RECORD_NUMBER,
    ("ID", "HEALTHPLAN"): PHICategory.HEALTH_PLAN_BENEFICIARY_NUMBER,
    ("ID", "ACCOUNT"): PHICategory.ACCOUNT_NUMBER,
    ("ID", "LICENSE"): PHICategory.CERTIFICATE_LICENSE_NUMBER,
    ("ID", "VEHICLE"): PHICategory.VEHICLE_IDENTIFIER,
    ("ID", "DEVICE"): PHICategory.DEVICE_IDENTIFIER,
    ("ID", "BIOID"): PHICategory.BIOMETRIC_IDENTIFIER,
    ("ID", "IDNUM"): PHICategory.OTHER_UNIQUE_IDENTIFIER,
}


@DATASET_REGISTRY.register("dataset.clinical_text.n2c2_deid")
class N2C2DeidDataset(BaseDatasetAdapter):
    """i2b2/n2c2 2014 de-identification corpus, from a user-supplied directory.

    Args:
        path: Directory of ``*.xml`` files. May instead be passed to
            :meth:`load`. Never fetched or created by this class.

    Example:
        >>> import contextlib, io, tempfile
        >>> from pathlib import Path
        >>> xml = (
        ...     '<?xml version="1.0"?><deIdi2b2><TEXT><![CDATA[Seen 2090-01-05.]]>'
        ...     '</TEXT><TAGS><DATE id="P0" start="5" end="15" text="2090-01-05" '
        ...     'TYPE="DATE" comment=""/></TAGS></deIdi2b2>'
        ... )
        >>> with tempfile.TemporaryDirectory() as d:
        ...     _ = (Path(d) / "doc1.xml").write_text(xml)
        ...     with contextlib.redirect_stdout(io.StringIO()):
        ...         docs = list(N2C2DeidDataset(path=d).load())
        >>> docs[0].spans[0].category.value
        'date'
    """

    def __init__(self, *, path: str | None = None) -> None:
        self._path = path

    @property
    def name(self) -> str:
        return "n2c2 2014 De-identification (i2b2)"

    @property
    def license(self) -> str:
        return _REGISTRATION_URL

    @property
    def requires_credentials(self) -> bool:
        return True

    def load(self, **kwargs: Any) -> Iterator[LabelledDocument]:
        """Validate the source now, then stream documents lazily.

        Raises:
            DatasetError: If no directory was supplied or it does not exist
                (the message names the registration page -- this class never
                downloads), or, while iterating, if a file is malformed or
                its tag offsets do not match its text.
        """
        path = kwargs.get("path", self._path)
        directory = Path(path) if path else None
        if directory is None or not directory.is_dir():
            raise DatasetError(
                "The n2c2 de-identification corpus is released only under a "
                "Data Use Agreement and is never downloaded automatically. "
                f"Register at {_REGISTRATION_URL}, obtain the data, and pass "
                "its directory as `path`.",
                context={"dataset": "n2c2_deid", "registration": _REGISTRATION_URL},
            )
        log.info("dataset.start", dataset="n2c2_deid", source=str(directory))
        return self._iter_documents(directory)

    def _iter_documents(self, directory: Path) -> Iterator[LabelledDocument]:
        for file in sorted(directory.glob("*.xml")):
            yield _parse_document(file)


def _parse_document(file: Path) -> LabelledDocument:
    ctx = {"dataset": "n2c2_deid", "filename": file.name}
    try:
        raw = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise DatasetError(f"Could not read {file.name}.", context=ctx) from e
    # stdlib ElementTree expands internal entities; a corpus file has no
    # business declaring any, so refuse rather than parse it.
    if "<!DOCTYPE" in raw or "<!ENTITY" in raw:
        raise DatasetError(
            f"{file.name} declares a DOCTYPE/ENTITY, which this reader refuses "
            "to parse.",
            context=ctx,
        )
    try:
        root = ET.fromstring(raw)  # nosec B314
    except ET.ParseError as e:
        raise DatasetError(f"{file.name} is not well-formed XML.", context=ctx) from e
    text_el = root.find("TEXT")
    if text_el is None or text_el.text is None:
        raise DatasetError(f"{file.name} has no <TEXT> element.", context=ctx)
    text = text_el.text
    spans: list[LabelledSpan] = []
    unscored = 0
    tags_el = root.find("TAGS")
    for tag in list(tags_el) if tags_el is not None else []:
        try:
            start, end = int(tag.attrib["start"]), int(tag.attrib["end"])
        except (KeyError, ValueError) as e:
            raise DatasetError(
                f"{file.name}: a <{tag.tag}> tag lacks integer start/end.",
                context=ctx,
            ) from e
        claimed = tag.attrib.get("text")
        if claimed is not None and text[start:end] != claimed:
            raise DatasetError(
                f"{file.name}: a <{tag.tag}> tag's text does not match "
                f"TEXT[{start}:{end}] -- offsets are misaligned (wrong offset "
                "convention, or line endings normalised on parse). Refusing to "
                "score misaligned spans.",
                context={**ctx, "tag": tag.tag, "start": start, "end": end},
            )
        category = _TAG_TO_CATEGORY.get((tag.tag, tag.attrib.get("TYPE", "")))
        if category is None:
            unscored += 1
            continue
        spans.append(LabelledSpan(category=category, start=start, end=end))
    return LabelledDocument(
        document_id=file.stem, text=text, spans=spans, unscored_spans=unscored
    )


_MEDDOCAN_SOURCE_URL = "https://zenodo.org/records/4279323"

# MEDDOCAN fine-grained TYPE (brat T-line second field) -> Safe Harbor
# category. A TYPE absent from this table is counted as unscored, never
# guessed at -- same convention as _TAG_TO_CATEGORY above. See the module
# docstring for why each omission is a deliberate choice, not an oversight.
#
# Source for the 29-type schema and its 8-category grouping (NAME,
# PROFESSION, LOCATION, AGE, DATE, CONTACT, ID, OTHER): the official
# evaluation script's `tags.py`
# (github.com/PlanTL-GOB-ES/MEDDOCAN-Evaluation-Script), read from its
# executable source, not reconstructed from the overview paper's PDF table.
_MEDDOCAN_TYPE_TO_CATEGORY: dict[str, PHICategory] = {
    # NAME
    "NOMBRE_SUJETO_ASISTENCIA": PHICategory.NAME,
    "NOMBRE_PERSONAL_SANITARIO": PHICategory.NAME,
    # OTHER (family members are still named individuals; Safe Harbor's
    # "Names" identifier is not limited to the patient)
    "FAMILIARES_SUJETO_ASISTENCIA": PHICategory.NAME,
    # LOCATION -- HOSPITAL/INSTITUCION/CENTRO_SALUD deliberately absent:
    # facility/organisation names, not a Safe Harbor identifier (matches
    # this file's existing treatment of n2c2's HOSPITAL/ORGANIZATION types)
    "CALLE": PHICategory.GEOGRAPHIC_SUBDIVISION,
    "TERRITORIO": PHICategory.GEOGRAPHIC_SUBDIVISION,
    "PAIS": PHICategory.GEOGRAPHIC_SUBDIVISION,
    # DATE
    "FECHAS": PHICategory.DATE,
    # CONTACT
    "NUMERO_TELEFONO": PHICategory.PHONE_NUMBER,
    "NUMERO_FAX": PHICategory.FAX_NUMBER,
    "CORREO_ELECTRONICO": PHICategory.EMAIL,
    "URL_WEB": PHICategory.URL,
    "DIREC_PROT_INTERNET": PHICategory.IP_ADDRESS,
    # ID
    "ID_SUJETO_ASISTENCIA": PHICategory.MEDICAL_RECORD_NUMBER,
    "ID_ASEGURAMIENTO": PHICategory.HEALTH_PLAN_BENEFICIARY_NUMBER,
    "NUMERO_BENEF_PLAN_SALUD": PHICategory.HEALTH_PLAN_BENEFICIARY_NUMBER,
    "ID_TITULACION_PERSONAL_SANITARIO": PHICategory.CERTIFICATE_LICENSE_NUMBER,
    "ID_CONTACTO_ASISTENCIAL": PHICategory.OTHER_UNIQUE_IDENTIFIER,
    "ID_EMPLEO_PERSONAL_SANITARIO": PHICategory.OTHER_UNIQUE_IDENTIFIER,
    "OTRO_NUMERO_IDENTIF": PHICategory.OTHER_UNIQUE_IDENTIFIER,
    "IDENTIF_VEHICULOS_NRSERIE_PLACAS": PHICategory.VEHICLE_IDENTIFIER,
    "IDENTIF_DISPOSITIVOS_NRSERIE": PHICategory.DEVICE_IDENTIFIER,
    "IDENTIF_BIOMETRICOS": PHICategory.BIOMETRIC_IDENTIFIER,
    # AGE, PROFESSION and the remainder of OTHER (PROFESION,
    # EDAD_SUJETO_ASISTENCIA, SEXO_SUJETO_ASISTENCIA,
    # OTROS_SUJETO_ASISTENCIA) are deliberately absent -> unscored.
}


@DATASET_REGISTRY.register("dataset.clinical_text.meddocan")
class MeddocanDataset(BaseDatasetAdapter):
    """MEDDOCAN Spanish clinical de-identification corpus, CC BY 4.0, open.

    Discharges the v1.0 de-identification benchmark gate (ADR-0009) with a
    real, third-party-reproducible number while i2b2/n2c2 registration stays
    closed. **A result from this adapter is a Spanish number** -- see the
    module docstring and ``mkdocs/benchmarks.md`` before publishing one.

    Args:
        path: Directory containing one split's ``*.txt``/``*.ann`` pairs
            (e.g. the extracted ``meddocan/train/brat/`` directory). May
            instead be passed to :meth:`load`. Never fetched automatically.

    Example:
        >>> import contextlib, io, tempfile
        >>> from pathlib import Path
        >>> ann = 'T1\\tFECHAS 5 15\\t03/03/1946\\n'
        >>> with tempfile.TemporaryDirectory() as d:
        ...     _ = (Path(d) / "doc1.txt").write_text("Fue: 03/03/1946.")
        ...     _ = (Path(d) / "doc1.ann").write_text(ann)
        ...     with contextlib.redirect_stdout(io.StringIO()):
        ...         docs = list(MeddocanDataset(path=d).load())
        >>> docs[0].spans[0].category.value
        'date'
    """

    def __init__(self, *, path: str | None = None) -> None:
        self._path = path

    @property
    def name(self) -> str:
        return "MEDDOCAN (Spanish de-identification, open)"

    @property
    def license(self) -> str:
        return f"CC BY 4.0 -- {_MEDDOCAN_SOURCE_URL}"

    @property
    def requires_credentials(self) -> bool:
        return False

    def load(self, **kwargs: Any) -> Iterator[LabelledDocument]:
        """Stream documents from one split directory.

        This method is itself a generator: calling it never touches the
        filesystem. Validation -- and the ``DatasetError`` below -- happens
        lazily, on first iteration.

        Raises:
            DatasetError: If no directory was supplied or it does not exist
                (the message names where to download the corpus -- this
                class never fetches it), or, while iterating, if a brat
                annotation's offsets do not match its text, declares a
                discontinuous span, or is otherwise malformed.
        """
        path = kwargs.get("path", self._path)
        directory = Path(path) if path else None
        if directory is None or not directory.is_dir():
            raise DatasetError(
                "MEDDOCAN is openly licensed (CC BY 4.0, no registration or "
                "DUA) but this adapter never downloads it automatically. "
                f"Download and extract meddocan.zip from {_MEDDOCAN_SOURCE_URL}, "
                "then pass one split's brat directory (train, dev or test) "
                "as `path`.",
                context={"dataset": "meddocan", "source": _MEDDOCAN_SOURCE_URL},
            )
        log.info("dataset.start", dataset="meddocan", source=str(directory))
        yield from self._iter_documents(directory)

    def _iter_documents(self, directory: Path) -> Iterator[LabelledDocument]:
        for text_file in sorted(directory.glob("*.txt")):
            ann_file = text_file.with_suffix(".ann")
            if not ann_file.is_file():
                # The MEDDOCAN background set ships .txt files with no
                # matching .ann (no gold annotations at all, by design --
                # not an error). Skip rather than raise.
                continue
            yield _parse_meddocan_document(text_file, ann_file)


def _parse_meddocan_document(text_file: Path, ann_file: Path) -> LabelledDocument:
    ctx = {"dataset": "meddocan", "filename": text_file.name}
    try:
        text = text_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise DatasetError(f"Could not read {text_file.name}.", context=ctx) from e
    try:
        ann_lines = ann_file.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise DatasetError(f"Could not read {ann_file.name}.", context=ctx) from e

    spans: list[LabelledSpan] = []
    unscored = 0
    for line in ann_lines:
        if not line.startswith("T"):
            # Brat also allows A (attribute), # (note), R (relation) and
            # E (event) lines. MEDDOCAN's entity-only annotation never uses
            # them, but skip rather than reject in case a future release
            # does -- only T-lines carry the PHI spans this adapter scores.
            continue
        fields = line.split("\t")
        if len(fields) < 2:
            raise DatasetError(
                f"{ann_file.name}: malformed brat line {line!r}.", context=ctx
            )
        label = fields[1].split()
        if len(label) < 3:
            raise DatasetError(
                f"{ann_file.name}: malformed brat annotation {line!r}.",
                context=ctx,
            )
        tag_type, start_str, end_str = label[0], label[1], label[2]
        if ";" in start_str or ";" in end_str or len(label) > 3:
            raise DatasetError(
                f"{ann_file.name}: a discontinuous (multi-range) brat span "
                f"is not supported: {line!r}.",
                context=ctx,
            )
        try:
            start, end = int(start_str), int(end_str)
        except ValueError as e:
            raise DatasetError(
                f"{ann_file.name}: non-integer offsets in {line!r}.",
                context=ctx,
            ) from e
        claimed = fields[2] if len(fields) > 2 else None
        if claimed is not None and text[start:end] != claimed:
            raise DatasetError(
                f"{ann_file.name}: annotation text does not match "
                f"TEXT[{start}:{end}] -- offsets are misaligned. Refusing to "
                "score misaligned spans.",
                context={**ctx, "type": tag_type, "start": start, "end": end},
            )
        category = _MEDDOCAN_TYPE_TO_CATEGORY.get(tag_type)
        if category is None:
            unscored += 1
            continue
        spans.append(LabelledSpan(category=category, start=start, end=end))
    return LabelledDocument(
        document_id=text_file.stem, text=text, spans=spans, unscored_spans=unscored
    )
