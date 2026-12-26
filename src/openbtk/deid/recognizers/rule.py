"""Regex/pattern-based PHI recognizer -- high precision, format-detectable
categories only (ADR-0006).

**Deliberately does not attempt ``NAME`` or ``GEOGRAPHIC_SUBDIVISION``.**
ADR-0006's own cited evidence is why: "rules miss novel formats, NER misses
structured identifiers." A name or a street address has no reliable regex
shape -- that is precisely the job ``NERRecognizer`` (task 2.4, not yet
built) exists to do. Claiming rule-based name detection here would be the
kind of unbenchmarked accuracy claim the no-claim-without-a-benchmark rule forbids.

Two groups of patterns live here:

* ``_PATTERNS`` -- one strict shape per category, matching what the synthetic
  corpus generates (tests/fixtures/labelled_phi_corpus.py) plus SSN, email and
  IPv4.
* ``_VARIANTS`` -- the other ways people commonly write the same identifiers:
  North American and Indian phone numbers, numbers in international form,
  dates with other separators or month names, labelled record numbers
  (``MRN: 4821093``, ``UHID No. ...``), spaced or masked SSNs, and the Indian
  Aadhaar and ABHA numbers. Aadhaar and ABHA have no Safe Harbor category of
  their own, so they are reported as ``OTHER_UNIQUE_IDENTIFIER``.

**Still not detected**, because the shape alone is ambiguous in clinical text:
a day and month in digits with no year (``3/14`` also reads as a score or a
fraction), a year alone (Safe Harbor allows it), a 7-digit local phone number
without a label, and record numbers with no label. Institution-specific
formats are what the "register a class" extensibility ADR-0006 calls for, not
a reason to keep growing this one file.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, ClassVar, Literal, NamedTuple

from openbtk.core.schemas import TextSpan
from openbtk.deid.recognizers.base import RECOGNIZER_REGISTRY, BaseRecognizer
from openbtk.deid.schemas import Detection, PHICategory

if TYPE_CHECKING:
    from collections.abc import Callable

# Each pattern is deliberately anchored to a specific, unambiguous shape
# rather than a loose one, favouring precision -- ADR-0006 assigns recall
# to NER and the ensemble, not to this recognizer alone. Order matters only
# in that more specific / prefixed patterns (MRN-, LIC-, SN-, ID-) are safe
# to check independently of each other since their prefixes don't collide.
_PATTERNS: dict[PHICategory, re.Pattern[str]] = {
    PHICategory.SSN: re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    # The local part may start only where a run of local-part characters starts
    # (the lookbehind), never at every word boundary inside the run. With a
    # leading ``\b`` the engine restarted the scan at each ``.``/``-`` of
    # ``a.a.a.a...`` and rescanned the rest of the run: quadratic in the text
    # length, so ~200 kB of dotted text stalled a document for over a minute
    # (M11 security review, S-2). A length cap would fix the time but match only
    # the tail of a long local part and leave its head un-redacted, so the start
    # is what is anchored, and the whole local part is still matched. The domain
    # takes any number of dot-separated labels, so ``sub.example.co.uk`` is
    # redacted whole rather than stopping at ``sub.example`` (S-5).
    PHICategory.EMAIL: re.compile(
        r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b"
    ),
    PHICategory.URL: re.compile(r"\bhttps?://[^\s,;]+"),
    PHICategory.IP_ADDRESS: re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    PHICategory.DATE: re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b"),
    # (NXX) NXX-XXXX -- the one format this milestone's corpus generates.
    # FAX_NUMBER shares this exact shape; disambiguated by a keyword-window
    # check in _classify_phone_or_fax, not by the pattern itself.
    PHICategory.PHONE_NUMBER: re.compile(r"\(\d{3}\)\s\d{3}-\d{4}"),
    PHICategory.MEDICAL_RECORD_NUMBER: re.compile(r"\bMRN-?\d{4,}\b", re.IGNORECASE),
    PHICategory.HEALTH_PLAN_BENEFICIARY_NUMBER: re.compile(r"\b[A-Z0-9]{2}\d{6}\b"),
    PHICategory.CERTIFICATE_LICENSE_NUMBER: re.compile(r"\bLIC-[A-Z0-9]{6}\b"),
    PHICategory.VEHICLE_IDENTIFIER: re.compile(r"\b[A-Z0-9]{3}-\d{4}\b"),
    PHICategory.DEVICE_IDENTIFIER: re.compile(r"\bSN-[A-Z0-9]{8}\b"),
    PHICategory.OTHER_UNIQUE_IDENTIFIER: re.compile(r"\bID-[0-9a-f]{8}\b"),
    # Account number is a bare 10-digit run -- checked last since it is the
    # least specific pattern here (no prefix, no punctuation) and most
    # likely to coincidentally match inside another category's digits.
    PHICategory.ACCOUNT_NUMBER: re.compile(r"\b\d{10}\b"),
}

# --------------------------------------------------------------- variants

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?"
    r"|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
# The same without "May", capitalised, for dates that carry no year.
_MONTH_NAME = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|June?|July?"
    r"|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DAY = r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?"
_YEAR = r"(?:19|20)\d{2}"

# One space-like character inside a number. Never a newline: two numbers on
# neighbouring lines are two numbers.
_GAP = r"[ \u00a0]"

_VERHOEFF_D = (
    "0123456789",
    "1234067895",
    "2340178956",
    "3401289567",
    "4012395678",
    "5987604321",
    "6598710432",
    "7659821043",
    "8765932104",
    "9876543210",
)
_VERHOEFF_P = (
    "0123456789",
    "1576283094",
    "5803796142",
    "8916043527",
    "9453126870",
    "4286573901",
    "2793806415",
    "7046913258",
)


def _passes_verhoeff(digits: str) -> bool:
    """The checksum an Aadhaar number's last digit satisfies."""
    check = 0
    for position, digit in enumerate(reversed(digits)):
        permuted = _VERHOEFF_P[position % 8][int(digit)]
        check = int(_VERHOEFF_D[check][int(permuted)])
    return check == 0


def _is_calendar_shaped(value: str) -> bool:
    """Whether the first two numbers can be a day and a month, in either order.

    Keeps ``45-99-20`` and similar codes from being read as dates."""
    first, second = (int(part) for part in re.split(r"[-/.]", value)[:2])
    return min(first, second) in range(1, 13) and max(first, second) in range(1, 32)


class _Variant(NamedTuple):
    """One more way an identifier is written.

    ``pattern`` captures the identifier itself in group ``v``; any label it
    needs (``MRN:``) stays outside the group and so stays in the text.
    ``accept`` is an optional second check on the captured value."""

    category: PHICategory
    pattern: re.Pattern[str]
    accept: Callable[[str], bool] | None = None


# Every quantifier here is either bounded or runs over a character class that
# cannot also match what follows it, so matching stays linear in the text
# (tests/security/test_redos.py).
_VARIANTS: tuple[_Variant, ...] = (
    # ---- phone numbers
    # North American: 555-234-5678, 555.234.5678, (555)234-5678, +1 555 234 5678,
    # with an optional extension.
    _Variant(
        PHICategory.PHONE_NUMBER,
        re.compile(
            rf"(?<![\w.+-])(?P<v>(?:\+?1[-. ]?)?(?:\(\d{{3}}\){_GAP}?|\d{{3}}[-.])"
            rf"\d{{3}}[-.]\d{{4}}(?:{_GAP}?(?:x|ext\.?){_GAP}?\d{{1,5}})?)(?![\w-])",
            re.IGNORECASE,
        ),
    ),
    # The same with spaces only. Both leading digits are 2-9 in a real number,
    # which keeps rows of lab values out.
    _Variant(
        PHICategory.PHONE_NUMBER,
        re.compile(
            rf"(?<![\w.+-])(?P<v>(?:\+?1{_GAP})?[2-9]\d{{2}}{_GAP}[2-9]\d{{2}}"
            rf"{_GAP}\d{{4}})(?![\w-])"
        ),
    ),
    # Indian mobile: ten digits from 6-9, written with +91 / 91 / 0 in front or
    # split 5-5. Ten bare digits already match ACCOUNT_NUMBER.
    _Variant(
        PHICategory.PHONE_NUMBER,
        re.compile(
            r"(?<![\w.+-])(?P<v>(?:(?:\+|00)?91[- ]?|0)[6-9]\d{4}[- ]?\d{5}"
            r"|[6-9]\d{4}[- ]\d{5})(?![\w-])"
        ),
    ),
    # Indian landline with its STD code: 020-25671234, (022) 2567 1234,
    # +91 20 2567 1234. Six-digit numbers only follow a four-digit code.
    _Variant(
        PHICategory.PHONE_NUMBER,
        re.compile(
            r"(?<![\w.+-])(?P<v>(?:(?:\+|00)91[- ]?(?:\d{2,4}[- ]|\(\d{2,4}\) ?)"
            r"|0\d{2,4}[- ]|\(0\d{2,4}\) ?)[2-7]\d{2,3}[- ]?\d{4}"
            r"|(?:0\d{4}[- ]|\(0\d{4}\) ?)[2-7]\d{5})(?![\w-])"
        ),
    ),
    # Any other country, in international form with a leading +.
    _Variant(
        PHICategory.PHONE_NUMBER,
        re.compile(
            r"(?<![\w+])(?P<v>\+(?!1[-. (]?\(?\d{3}|91)[1-9](?:[-. ()]{0,2}\d){7,14})"
            r"(?!\d)"
        ),
    ),
    # Labelled: local and unspaced numbers that nothing else here would claim.
    _Variant(
        PHICategory.PHONE_NUMBER,
        re.compile(
            r"\b(?:phone|telephone|tel|mobile|mob|cell|whatsapp|contact|fax)"
            r"(?: ?(?:no|number|num))?\.?[ \t]{0,3}[:#=-]?[ \t]{0,3}"
            r"(?P<v>\d{3,5}[-. ]?\d{4,5}(?:[- ]\d{4})?)(?!\d)",
            re.IGNORECASE,
        ),
    ),
    # ---- dates
    # 14-03-2021, 14.03.2021, 3/14/21, 14-03-21
    _Variant(
        PHICategory.DATE,
        re.compile(
            r"(?<![\w./-])(?P<v>\d{1,2}(?P<s>[-/.])\d{1,2}(?P=s)\d{4}"
            r"|\d{1,2}(?P<t>[-/])\d{1,2}(?P=t)\d{2})"
            r"(?![\w/-]|\.\d| ?(?:mg|mcg|ml|g|units?)\b)"
        ),
        _is_calendar_shaped,
    ),
    # 2021-03-14, 2021/3/14, and the date part of 2021-03-14T09:30
    _Variant(
        PHICategory.DATE,
        re.compile(
            rf"(?<![\w./-])(?P<v>{_YEAR}(?P<s>[-/.])(?:0?[1-9]|1[0-2])(?P=s)"
            r"(?:0?[1-9]|[12]\d|3[01]))(?!\d|[-/.]\d)"
        ),
    ),
    # 14 March 2021, 14th Mar, 2021, 14-Mar-21, 14MAR2021
    _Variant(
        PHICategory.DATE,
        re.compile(
            rf"(?<![\w./-])(?P<v>{_DAY}(?:[-/. ]| of )?{_MONTH}\.?"
            rf"(?:,? ?|[-/])(?:{_YEAR}|'?\d{{2}}(?=[^\w.%/]|\.?$|\. )))(?![\w])",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    # March 14, 2021, Mar 14th 2021, Mar-14-2021
    _Variant(
        PHICategory.DATE,
        re.compile(
            rf"(?<![\w./-])(?P<v>{_MONTH}\.?[- ]{_DAY}(?:,? |,|-){_YEAR})(?!\w)",
            re.IGNORECASE,
        ),
    ),
    # March 2021, Mar-2021, Mar, 2021
    _Variant(
        PHICategory.DATE,
        re.compile(
            rf"(?<![\w./-])(?P<v>{_MONTH}\.?(?:,? |[-/]){_YEAR})(?!\w)",
            re.IGNORECASE,
        ),
    ),
    # 14 March / March 14 with no year. Capitalised only, and never "May",
    # which is also a verb ("patient may 10 minutes later...").
    _Variant(
        PHICategory.DATE,
        re.compile(
            rf"(?<![\w./-])(?P<v>{_DAY} {_MONTH_NAME}|{_MONTH_NAME}\.? {_DAY})"
            r"(?![\w%/-]|\.\d)"
        ),
    ),
    # 03/2021
    _Variant(
        PHICategory.DATE,
        re.compile(rf"(?<![\w./-])(?P<v>(?:0?[1-9]|1[0-2])/{_YEAR})(?![\w/-])"),
    ),
    # ---- social security numbers
    _Variant(
        PHICategory.SSN,
        re.compile(
            rf"(?<![\w-])(?P<v>\d{{3}}{_GAP}\d{{2}}{_GAP}\d{{4}}"
            r"|[xX*]{3}[- ]?[xX*]{2}[- ]?\d{4})(?![\w-])"
        ),
    ),
    _Variant(
        PHICategory.SSN,
        re.compile(
            r"\b(?:SSN|social security (?:no|number|num))\b\.?[ \t]{0,3}[:#=-]?"
            r"[ \t]{0,3}(?P<v>\d{9})(?!\d)",
            re.IGNORECASE,
        ),
    ),
    # ---- labelled record numbers. The value must hold a digit, so
    # "MRN: pending" is left alone.
    _Variant(
        PHICategory.MEDICAL_RECORD_NUMBER,
        re.compile(
            r"\b(?:MRN|MR|UHID|medical record|med rec|hospital|hosp|patient"
            r"|registration|regn?|CR|IPD?|OPD?|admission)\b\.?"
            r"(?: ?(?:no|number|num|id)\b\.?|(?<=MRN)|(?<=UHID)|(?<=MRN\.)"
            r"|(?<=UHID\.))[ \t]{0,3}[:#=-]{0,2}[ \t]{0,3}"
            r"(?P<v>(?=[A-Z0-9/-]{0,24}\d)[A-Z0-9][A-Z0-9/-]{2,}[A-Z0-9])",
            re.IGNORECASE,
        ),
    ),
    # ---- Indian health and identity numbers
    # ABHA number: 14 digits, printed 2-4-4-4.
    _Variant(
        PHICategory.OTHER_UNIQUE_IDENTIFIER,
        re.compile(
            r"(?<![\w-])(?P<v>\d{2}(?P<s>[- ])\d{4}(?P=s)\d{4}(?P=s)\d{4})(?![\w-])"
        ),
    ),
    _Variant(
        PHICategory.OTHER_UNIQUE_IDENTIFIER,
        re.compile(
            r"\b(?:ABHA|health id)(?: ?(?:no|number|id))?\.?[ \t]{0,3}[:#=-]?"
            r"[ \t]{0,3}(?P<v>\d{14})(?!\d)",
            re.IGNORECASE,
        ),
    ),
    # ABHA address: name@abdm, or @sbx in the sandbox. No dot, so not an e-mail.
    _Variant(
        PHICategory.OTHER_UNIQUE_IDENTIFIER,
        re.compile(
            r"(?<![A-Za-z0-9._-])(?P<v>[A-Za-z0-9._-]+@(?:abdm|sbx))(?![\w.-]*\w)",
            re.IGNORECASE,
        ),
    ),
    # Aadhaar: 12 digits, never starting with 0 or 1, printed 4-4-4. A masked
    # one keeps only the last four.
    _Variant(
        PHICategory.OTHER_UNIQUE_IDENTIFIER,
        re.compile(
            r"(?<![\w-])(?<!\d )(?P<v>[2-9]\d{3}(?P<s>[- ])\d{4}(?P=s)\d{4}"
            r"|[xX*]{4}[- ]?[xX*]{4}[- ]?\d{4})(?![\w-]| \d{4}\b)"
        ),
    ),
    # Unspaced, a 12-digit number is only taken for an Aadhaar number when it
    # is labelled as one or its check digit is right.
    _Variant(
        PHICategory.OTHER_UNIQUE_IDENTIFIER,
        re.compile(r"(?<![\w.+-])(?P<v>[2-9]\d{11})(?![\w-]|\.\d)"),
        _passes_verhoeff,
    ),
    _Variant(
        PHICategory.OTHER_UNIQUE_IDENTIFIER,
        re.compile(
            r"\b(?:aadhaa?r|UIDAI|UID)(?: ?(?:card|no|number|id)){0,2}\.?[ \t]{0,3}"
            r"[:#=-]?[ \t]{0,3}(?P<v>\d{4}[- ]?\d{4}[- ]?\d{4})(?!\d)",
            re.IGNORECASE,
        ),
    ),
)

_FAX_CONTEXT_RE = re.compile(r"\bfax\b[^\n\d]{0,14}$", re.IGNORECASE)
_FAX_CONTEXT_WINDOW = 20
"""How many characters before a phone-shaped match to look for the word
"fax" -- both PHONE_NUMBER and FAX_NUMBER share an identical regex shape
(a real-world limitation of format-only detection), so this is the only
signal available to tell them apart without NER-level context understanding.
Wide enough for "Fax Number: ", and the word must lead straight to the number
(no digit or line break between them)."""


@RECOGNIZER_REGISTRY.register("recognizer.general.rule")
class RuleRecognizer(BaseRecognizer):
    """High-precision, regex-based PHI detection. See module docstring for
    exactly which categories this does and does not attempt.

    Example:
        >>> r = RuleRecognizer()
        >>> hits = r.detect("SSN: 123-45-6789")
        >>> hits[0].category
        <PHICategory.SSN: 'ssn'>
    """

    method: ClassVar[Literal["rule", "ner", "llm_verifier"]] = "rule"

    def detect(self, text: str) -> list[Detection]:
        detections: list[Detection] = []
        # A labelled value can also match its category's strict pattern
        # ("MRN: MRN-1234567"); report one span once.
        seen: set[tuple[PHICategory, int, int]] = set()

        def add(category: PHICategory, start: int, end: int) -> None:
            resolved = self._resolve_category(category, text, start)
            if (resolved, start, end) in seen:
                return
            seen.add((resolved, start, end))
            detections.append(
                Detection(
                    category=resolved,
                    span=TextSpan(
                        start=start,
                        end=end,
                        label=resolved.value,
                        confidence=0.95,
                    ),
                    confidence=0.95,
                    method=self.method,
                )
            )

        # Variants first: SpanMerger keeps the earliest of two equal spans, and
        # a label ("Mobile: ...") says more than a bare run of digits does.
        for variant in _VARIANTS:
            for match in variant.pattern.finditer(text):
                if variant.accept is None or variant.accept(match["v"]):
                    add(variant.category, match.start("v"), match.end("v"))
        for category, pattern in _PATTERNS.items():
            for match in pattern.finditer(text):
                add(category, match.start(), match.end())
        return detections

    @staticmethod
    def _resolve_category(
        category: PHICategory, text: str, match_start: int
    ) -> PHICategory:
        """Disambiguate PHONE_NUMBER vs. FAX_NUMBER by a keyword window --
        the only two categories sharing an identical pattern here."""
        if category is not PHICategory.PHONE_NUMBER:
            return category
        window_start = max(0, match_start - _FAX_CONTEXT_WINDOW)
        if _FAX_CONTEXT_RE.search(text[window_start:match_start]):
            return PHICategory.FAX_NUMBER
        return category
