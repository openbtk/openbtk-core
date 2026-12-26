"""Transform: turn detected spans into de-identified text (docs/04_API_DESIGN.md
section 5, ``DeidMode``).

Operates on the original document text plus a **non-overlapping**,
sorted-by-start list of ``Detection`` spans (``SpanMerger``'s job to
guarantee that; this module defends against a violation but does not fix
one -- see ``_apply_over_text``). Slicing ``text[span.start:span.end]`` to
find out what's actually being replaced is legitimate and necessary here,
in a way it is deliberately NOT in ``Detection`` itself: a report must
never carry the original value, but the transform step's whole job is to
consume it exactly once and turn it into something safe.

Five modes:

  * ``REDACT`` -- uniform ``[REDACTED]``. No category information leaked.
  * ``TAG`` -- ``[CATEGORY]`` (e.g. ``[NAME]``). Useful for downstream NLP
    that needs entity boundaries and types without real content.
  * ``HASH`` -- ``[CATEGORY_HASH_xxxxxxxx]``, an HMAC-SHA256 of the original
    value, keyed (never a plain hash -- the same rainbow-table weakness
    ``ConsistencyStore``'s docstring explains applies here too). Stable
    across calls with the same key with no stored state at all: the hash
    is a pure function of ``(key, category, original)``.
  * ``SURROGATE`` -- a human-readable, sequential placeholder
    (``[NAME_1]``, ``[NAME_2]``, ...), stable per
    ``(patient_id, category, original)`` via ``ConsistencyStore``.
  * ``DATE_SHIFT`` -- shifts a parsed date by a per-patient, deterministic
    number of days (derived the same way ``HASH`` derives its token: an
    HMAC of ``(key, patient_id)``, no stored state). Every date belonging
    to the same patient shifts by the same amount, so the *interval*
    between any two of a patient's dates is preserved exactly --
    docs/07_TEST_CHARTER.md section 3.4's named property.
    Every non-date identifier found alongside them is redacted (``[REDACTED]``),
    and so is a date that does not name one certain day: no day or year
    (``March 2021``), a two-digit year, or digits that fit no reading. All-digit
    dates are read month first, or day first when another date in the same text
    can only be day first (``25/12/2020``).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING

from openbtk.core.errors import DeidError
from openbtk.deid.consistency import ConsistencyStore
from openbtk.deid.schemas import DeidMode, PHICategory

if TYPE_CHECKING:
    from collections.abc import Sequence

    from openbtk.deid.schemas import Detection

_MAX_SHIFT_DAYS = 365
"""Half-width of the per-patient date shift range: shifts land in
[-365, 365] days. No significance beyond "large enough that the shift
itself carries no information about the original date"."""

_MONTH_FIRST: tuple[str, ...] = ("%m/%d/%Y",)
_DAY_FIRST: tuple[str, ...] = ("%d/%m/%Y",)
_FIXED_ORDER: tuple[str, ...] = (
    "%Y/%m/%d",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d %Y",
    "%B %d %Y",
)
"""Formats this transform can parse for DATE_SHIFT, after ``_normalise_date``
has reduced separators, ordinals and case. They cover every full date
``RuleRecognizer`` detects; extending this list is a config-level concern, not
an architectural one."""

_ALL_DIGIT_DATE_RE = re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.]\d{4}")


def _hmac_digest(key: bytes, *parts: str) -> bytes:
    mac = hmac.new(key, digestmod=hashlib.sha256)
    for part in parts:
        mac.update(part.encode("utf-8"))
        mac.update(b"\x00")
    return mac.digest()


def _hash_token(key: bytes, category: PHICategory, original: str) -> str:
    digest = _hmac_digest(key, category.value, original).hex()
    return f"[{category.value.upper()}_HASH_{digest[:8]}]"


def _normalise_date(value: str) -> str:
    """``14th Mar, 2021`` / ``14-MAR-2021`` -> ``14 Mar 2021``;
    ``14.03.2021`` -> ``14/03/2021``."""
    if not any(ch.isalpha() for ch in value):
        return re.sub(r"[-.]", "/", value)
    text = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", value, flags=re.IGNORECASE)
    text = re.sub(r"\bof\b", " ", text, flags=re.IGNORECASE)
    parts = re.findall(r"\d+|[A-Za-z]+", text)
    # strptime knows "Sep", not "Sept".
    return " ".join("Sep" if p.lower() == "sept" else p.capitalize() for p in parts)


def _is_day_first(dates: Sequence[str]) -> bool:
    """Whether the all-digit dates in one text are written day first.

    Only when at least one of them can be nothing else and none of them must be
    month first; otherwise month first, as before."""
    orders = {
        "day" if int(m[1]) > 12 else "month"
        for m in map(_ALL_DIGIT_DATE_RE.fullmatch, dates)
        if m is not None and (int(m[1]) > 12) != (int(m[2]) > 12)
    }
    return orders == {"day"}


def _parse_date(value: str, *, day_first: bool = False) -> date | None:
    """The day ``value`` names, or ``None`` if it does not name one for certain.

    Raises:
        DeidError: If ``value`` holds no digit at all, so it was never a date
            and whatever detected it is wrong.
    """
    normalised = _normalise_date(value)
    for fmt in (*(_DAY_FIRST if day_first else _MONTH_FIRST), *_FIXED_ORDER):
        try:
            # .date() immediately discards any time/tz component -- these
            # formats are calendar dates, which have no timezone concept to
            # begin with.
            return datetime.strptime(normalised, fmt).date()  # noqa: DTZ007
        except ValueError:
            continue
    if any(ch.isdigit() for ch in value):
        return None
    raise DeidError(
        "DATE_SHIFT could not parse a detected date in any known format.",
        context={"formats_tried": [*_MONTH_FIRST, *_DAY_FIRST, *_FIXED_ORDER]},
    )


def _patient_shift_days(key: bytes, patient_id: str) -> int:
    digest = _hmac_digest(key, "date_shift", patient_id)
    span = 2 * _MAX_SHIFT_DAYS + 1
    return (int.from_bytes(digest[:8], "big") % span) - _MAX_SHIFT_DAYS


class Transform:
    """Applies one ``DeidMode`` to every detected span in a document.

    Example:
        >>> from openbtk.core.schemas import TextSpan
        >>> from openbtk.deid.schemas import Detection
        >>> d = Detection(
        ...     category=PHICategory.SSN,
        ...     span=TextSpan(start=5, end=16, label="ssn", confidence=0.9),
        ...     confidence=0.9,
        ...     method="ensemble",
        ... )
        >>> Transform(DeidMode.REDACT).apply("SSN: 123-45-6789.", [d])
        'SSN: [REDACTED].'
    """

    def __init__(
        self,
        mode: DeidMode,
        *,
        key: bytes | None = None,
        consistency_store: ConsistencyStore | None = None,
    ) -> None:
        self._mode = mode
        # Random per-instance by default, exactly like ConsistencyStore's
        # own default -- a fixed, hardcoded key would make HASH/DATE_SHIFT
        # output guessable via a precomputed dictionary, defeating the
        # entire reason this module uses HMAC instead of a plain hash.
        # Pass an explicit key for cross-run reproducibility.
        self._key = key if key is not None else os.urandom(32)
        self._store = (
            consistency_store if consistency_store is not None else ConsistencyStore()
        )
        self._surrogate_counters: dict[PHICategory, int] = {}

    def apply(
        self,
        text: str,
        detections: Sequence[Detection],
        *,
        patient_id: str = "",
    ) -> str:
        """Replace every detected span in ``text`` per this transform's mode.

        Args:
            text: The original document text.
            detections: Non-overlapping detections, any order. Overlap is
                detected and raises rather than silently producing
                corrupted output -- SpanMerger's job is to guarantee this
                never happens; this is a defence, not a recovery path.
            patient_id: Required for SURROGATE and DATE_SHIFT (both need a
                stable per-patient identity); ignored by the other three
                modes.

        Raises:
            DeidError: If two detections overlap, or (DATE_SHIFT only) a
                detected "date" holds no digits at all.
        """
        ordered = sorted(detections, key=lambda d: d.span.start)
        day_first = self._mode is DeidMode.DATE_SHIFT and _is_day_first(
            [
                text[d.span.start : d.span.end]
                for d in ordered
                if d.category is PHICategory.DATE
            ]
        )
        pieces: list[str] = []
        cursor = 0
        for detection in ordered:
            span = detection.span
            if span.start < cursor:
                raise DeidError(
                    "Transform received overlapping detections -- "
                    "SpanMerger must run first.",
                    context={"span_start": span.start, "previous_end": cursor},
                )
            pieces.append(text[cursor : span.start])
            original = text[span.start : span.end]
            pieces.append(
                self._replacement(
                    original, detection.category, patient_id, day_first=day_first
                )
            )
            cursor = span.end
        pieces.append(text[cursor:])
        return "".join(pieces)

    def _replacement(
        self,
        original: str,
        category: PHICategory,
        patient_id: str,
        *,
        day_first: bool = False,
    ) -> str:
        if self._mode is DeidMode.REDACT:
            return "[REDACTED]"
        if self._mode is DeidMode.TAG:
            return f"[{category.value.upper()}]"
        if self._mode is DeidMode.HASH:
            return _hash_token(self._key, category, original)
        if self._mode is DeidMode.SURROGATE:
            return self._store.get_or_create_surrogate(
                patient_id=patient_id,
                category=category,
                original=original,
                surrogate_factory=lambda: self._next_surrogate(category),
            )
        # DeidMode.DATE_SHIFT is the only remaining member. It defines a
        # replacement for DATES only; every other identifier in the same text
        # (a phone number, an SSN) still has to go, and REDACT is the
        # conservative choice. (Before this branch existed, any non-date span
        # was fed to the date parser and the whole document failed.)
        if category is not PHICategory.DATE:
            return "[REDACTED]"
        parsed = _parse_date(original, day_first=day_first)
        if parsed is None:
            # "March 2021" or "14/3/21": still an identifier, but shifting a
            # guess would put a wrong interval in the record.
            return "[REDACTED]"
        shift = _patient_shift_days(self._key, patient_id)
        return (parsed + timedelta(days=shift)).isoformat()

    def _next_surrogate(self, category: PHICategory) -> str:
        self._surrogate_counters[category] = (
            self._surrogate_counters.get(category, 0) + 1
        )
        return f"[{category.value.upper()}_{self._surrogate_counters[category]}]"
