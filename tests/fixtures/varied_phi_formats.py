"""Synthetic identifiers in the many ways people write them, with ground truth.

``labelled_phi_corpus`` writes every category in exactly one shape, so a
recognizer can score 1.0 on it and still miss ``555-234-5678``. This fixture is
the counterweight: each category appears in several common shapes, inside short
clinical sentences, next to a list of clinical text that must be left alone.

No real PHI, ever (the no-real-PHI rule): every value is drawn from a seeded
``random.Random``. Aadhaar numbers are built with a deliberately WRONG check
digit, so none can be a number that was ever issued.

Like ``labelled_phi_corpus``, this is written by the same project as the
recognizer. It is a regression gate, not evidence of accuracy on real notes.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Final

from openbtk.deid.recognizers.rule import _passes_verhoeff
from openbtk.deid.schemas import PHICategory

if TYPE_CHECKING:
    from collections.abc import Callable

DEFAULT_SEED: Final = 20261226
_MONTHS: Final = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def _d(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def _nanp(rng: random.Random) -> tuple[str, str, str]:
    return (f"{rng.randint(2, 9)}{_d(rng, 2)}", f"{rng.randint(2, 9)}{_d(rng, 2)}",
            _d(rng, 4))  # fmt: skip


def _mobile(rng: random.Random) -> tuple[str, str]:
    return f"{rng.randint(6, 9)}{_d(rng, 4)}", _d(rng, 5)


def _day(rng: random.Random) -> tuple[int, int, int]:
    return rng.randint(1, 28), rng.randint(1, 12), rng.randint(1935, 2025)


def _aadhaar(rng: random.Random) -> tuple[str, str, str]:
    while True:
        digits = f"{rng.randint(2, 9)}{_d(rng, 11)}"
        if not _passes_verhoeff(digits):
            return digits[:4], digits[4:8], digits[8:]


def _mon(month: int) -> str:
    return _MONTHS[month - 1]


_P, _D = PHICategory.PHONE_NUMBER, PHICategory.DATE
_M, _O = PHICategory.MEDICAL_RECORD_NUMBER, PHICategory.OTHER_UNIQUE_IDENTIFIER

# (name, category, text before the value, the value)
_Shape = tuple[str, PHICategory, str, "Callable[[random.Random], str]"]
SHAPES: Final[tuple[_Shape, ...]] = (
    ("us-dashes", _P, "Call ", lambda r: "-".join(_nanp(r))),
    ("us-dots", _P, "Call ", lambda r: ".".join(_nanp(r))),
    ("us-spaces", _P, "Call ", lambda r: " ".join(_nanp(r))),
    ("us-parens-tight", _P, "Call ", lambda r: "({}){}-{}".format(*_nanp(r))),
    ("us-country-code", _P, "Call ", lambda r: "+1 {} {} {}".format(*_nanp(r))),
    ("us-extension", _P, "Call ", lambda r: "{}-{}-{} x204".format(*_nanp(r))),
    ("in-mobile-plus91", _P, "Attender ", lambda r: "+91 {} {}".format(*_mobile(r))),
    ("in-mobile-dash", _P, "Attender ", lambda r: "+91-{}{}".format(*_mobile(r))),
    ("in-mobile-zero", _P, "Attender ", lambda r: "0{}{}".format(*_mobile(r))),
    ("in-mobile-split", _P, "Attender ", lambda r: "{} {}".format(*_mobile(r))),
    ("in-mobile-label", _P, "Mob: ", lambda r: "{}{}".format(*_mobile(r))),
    ("in-landline", _P, "Clinic ", lambda r: f"020-2{_d(r, 7)}"),
    ("in-landline-parens", _P, "Clinic ", lambda r: f"(022) 2{_d(r, 3)} {_d(r, 4)}"),
    ("uk", _P, "GP ", lambda r: f"+44 20 7{_d(r, 3)} {_d(r, 4)}"),
    ("fax-label", PHICategory.FAX_NUMBER, "Fax Number: ",
     lambda r: "-".join(_nanp(r))),
    ("dmy-slash", _D, "Seen ", lambda r: "{:02d}/{:02d}/{}".format(*_day(r))),
    ("dmy-dash", _D, "Seen ", lambda r: "{:02d}-{:02d}-{}".format(*_day(r))),
    ("dmy-dot", _D, "Seen ", lambda r: "{:02d}.{:02d}.{}".format(*_day(r))),
    ("two-digit-year", _D, "Seen ",
     lambda r: "{}/{}/{:02d}".format(*_day(r)[:2], r.randint(0, 99))),
    ("iso", _D, "Seen ", lambda r: "{2}-{1:02d}-{0:02d}".format(*_day(r))),
    ("day-month-name", _D, "Seen ",
     lambda r: (lambda d, m, y: f"{d} {_mon(m)} {y}")(*_day(r))),
    ("day-mon-dash", _D, "Seen ",
     lambda r: (lambda d, m, y: f"{d:02d}-{_mon(m)[:3]}-{y}")(*_day(r))),
    ("month-name-day", _D, "Seen ",
     lambda r: (lambda d, m, y: f"{_mon(m)} {d}, {y}")(*_day(r))),
    ("ordinal", _D, "Seen ", lambda r: f"14th {_mon(r.randint(1, 12))} 2021"),
    ("month-year", _D, "Since ",
     lambda r: (lambda _, m, y: f"{_mon(m)} {y}")(*_day(r))),
    ("mrn-colon", _M, "MRN: ", lambda r: _d(r, 7)),
    ("mrn-no", _M, "MRN No. ", lambda r: _d(r, 8)),
    ("mrn-long", _M, "Medical Record Number: ", lambda r: _d(r, 9)),
    ("uhid", _M, "UHID: ", lambda r: f"KH{_d(r, 7)}"),
    ("ip-no", _M, "IP No. ", lambda r: f"2024/{_d(r, 5)}"),
    ("patient-id", _M, "Patient ID: ", lambda r: f"P-{_d(r, 6)}"),
    ("ssn-spaces", PHICategory.SSN, "SSN ",
     lambda r: f"{_d(r, 3)} {_d(r, 2)} {_d(r, 4)}"),
    ("ssn-unspaced", PHICategory.SSN, "SSN: ", lambda r: _d(r, 9)),
    ("aadhaar-spaces", _O, "ID proof ", lambda r: " ".join(_aadhaar(r))),
    ("aadhaar-label", _O, "Aadhaar No: ", lambda r: "".join(_aadhaar(r))),
    ("abha-dashes", _O, "Health card ",
     lambda r: f"91-{_d(r, 4)}-{_d(r, 4)}-{_d(r, 4)}"),
    ("abha-label", _O, "ABHA number: ", lambda r: _d(r, 14)),
    ("abha-address", _O, "Linked as ", lambda r: f"patient.{_d(r, 4)}@abdm"),
)  # fmt: skip

CLINICAL_TEXT_WITHOUT_PHI: Final[tuple[str, ...]] = (
    "BP 120/80 mmHg, HR 72, RR 16, SpO2 98%, temp 98.6 F.",
    "Metformin 500 mg BID, amlodipine 5 mg OD, insulin 10 units at 22:00.",
    "Na 138, K 4.2, Cl 101, CO2 24, creatinine 1.1-1.3 mg/dL.",
    "WBC 7.2, Hgb 13.5, platelets 250000. Glucose 110 145 180 mg/dL.",
    "Pain 3/10, strength 5/5, GCS 15/15, ABG 7.35/45/80.",
    "Prednisolone 10-20-30 mg taper, follow up in 2-3 weeks.",
    "ICD-10 E11.9, I10, Z79.4. CPT 99213. LOINC 4548-4.",
    "Troponin 0.04 ng/mL at 10:30. Titre 1:320. FEV1/FVC 0.72.",
    "Height 170 cm, weight 72.5 kg, age 45. T2 N0 M0.",
    "MRN: pending. Hospital ID: not issued. Patient no known allergies.",
    "Patient may 10 minutes later stand. He may 5 days after resume work.",
    "C5-6-7 fusion, L4-5 disc bulge, chest x-ray 2 views, contact lens 14.2 8.6.",
    "CR 1.2 mg/dL. MR 1500 ms. Admission 12 days. Diabetic since 2009.",
    "Contact 200 400 participants. Software version 1.2.10.",
)


def shape_ids() -> list[str]:
    return [shape[0] for shape in SHAPES]


def samples(
    name: str, *, n: int = 40, seed: int = DEFAULT_SEED
) -> list[tuple[str, PHICategory, str, int]]:
    """``n`` sentences holding one identifier each, in the shape ``name``.

    Returns:
        ``(text, category, value, start)`` tuples.

    Example:
        >>> text, _, value, start = samples("us-dashes", n=1)[0]
        >>> text[start : start + len(value)] == value
        True
    """
    category, lead, make = next(s[1:] for s in SHAPES if s[0] == name)
    rng = random.Random(f"{seed}:{name}")
    out = []
    for _ in range(n):
        value = make(rng)
        start = len("Stable overnight. ") + len(lead)
        text = f"Stable overnight. {lead}{value}, then 5 mg at night."
        out.append((text, category, value, start))
    return out
