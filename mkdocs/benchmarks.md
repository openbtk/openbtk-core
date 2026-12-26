# Benchmarks

Openbtk's rule 14: **no accuracy number without a harness in the repository
that reproduces it.** This page lists every published de-identification
number, the exact command that regenerates it, and — just as importantly —
what has **not** been measured.

## What is and is not measured

| Corpus | Status |
|---|---|
| Seeded synthetic corpus (`tests/fixtures/labelled_phi_corpus.py`) | **Measured** — tables below |
| MEDDOCAN (Spanish, open, CC BY 4.0) | **Measured, on real annotated clinical text** — table below. A *Spanish* result; see the caveats in that section before reading it as English accuracy |
| i2b2 / n2c2 2014 de-identification challenge | **Not run.** As of this writing, the Harvard DBMI Data Portal states "Registration is not open ... at this time" on every n2c2 dataset page, and has done so continuously since 2024-09-06 (no restoration date given) — see the "Running the n2c2 / i2b2 benchmark yourself" section below (ADR-0009 records the full finding). This is a standing external blocker, not a task left undone: no new applicant can currently obtain this corpus. The harness and dataset adapter exist and are tested on hand-built files in the corpus's format; no i2b2/n2c2 number is published because none has been produced. |

!!! warning "Read the synthetic numbers for what they are"
    The synthetic corpus is generated from templates (Faker plus fixed
    formats) by the same project that wrote the recognizers, so a high score
    on it is a **regression gate and a sanity check, not evidence of
    real-world accuracy**. Real clinical text is messier than any template.
    Treat these figures as an upper bound, and expect lower numbers on real
    notes. Also note the two categories the default configuration cannot
    detect at all (`name`, `geographic_subdivision`): the default
    `DeidEngine` runs only the rule recognizer, so *names are not removed by
    default* — enable the NER recognizer (`recognizers=["rule", "ner"]`).

A second synthetic set, `tests/fixtures/varied_phi_formats.py`, writes the same
identifiers in 38 other common ways. It was added in v1.1.1, because the seeded
corpus uses one fixed shape per category and so could score 1.000 while
`555-010-2345` went undetected. `tests/accuracy/test_deid_varied_formats.py`
requires every sample to be covered end to end, and a list of clinical sentences
without identifiers to be left untouched. It is a pass/fail gate, so no accuracy
figure is quoted from it.

## Matching rule

Scoring is **relaxed entity-level overlap**, not the stricter boundary-exact
or token-level scoring some challenges use. A ground-truth span is found if
any detection overlaps it by at least one character. Two views are reported:

* **category-aware** — the detection must carry the same Safe Harbor category
  (per-category rows and the *overall* row, micro-averaged);
* **binary (any PHI)** — category ignored; was the span detected as anything?
  This is the leak-relevant view.

The implementation is `openbtk.eval.deid`, shared by the CI accuracy gate, the
MEDDOCAN benchmark and the n2c2 harness, so a published number and a
regression gate cannot disagree about what was measured.

## Default configuration: rule recognizer

Regenerate: `python tests/accuracy/report.py`

<!-- benchmark:rule:start -->
### Synthetic corpus, recognizers: rule

25 documents; matching: relaxed span overlap (any overlapping detection counts).

| Category | TP | FP | FN | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| account_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| certificate_license_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| date | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| device_identifier | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| email | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| fax_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| geographic_subdivision | 0 | 0 | 25 | 1.000 | 0.000 | 0.000 | 0.000 |
| health_plan_beneficiary_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| ip_address | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| medical_record_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| name | 0 | 0 | 25 | 1.000 | 0.000 | 0.000 | 0.000 |
| other_unique_identifier | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| phone_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| ssn | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| url | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| vehicle_identifier | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| **overall (category-aware)** | 350 | 0 | 50 | 1.000 | 0.875 | 0.933 | 0.897 |
| **binary (any PHI)** | 350 | 0 | 50 | 1.000 | 0.875 | 0.933 | 0.897 |

<!-- benchmark:rule:end -->

## Full ensemble: rule + NER

Regenerate: `python tests/accuracy/report.py --recognizers rule,ner`
(requires `python -m spacy download en_core_web_sm` -- `spacy` itself ships
with `pip install openbtk`).

<!-- benchmark:ner:start -->
### Synthetic corpus, recognizers: rule + ner

25 documents; matching: relaxed span overlap (any overlapping detection counts).

| Category | TP | FP | FN | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| account_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| certificate_license_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| date | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| device_identifier | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| email | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| fax_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| geographic_subdivision | 2 | 0 | 23 | 1.000 | 0.080 | 0.148 | 0.098 |
| health_plan_beneficiary_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| ip_address | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| medical_record_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| name | 24 | 40 | 1 | 0.375 | 0.960 | 0.539 | 0.732 |
| other_unique_identifier | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| phone_number | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| ssn | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| url | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| vehicle_identifier | 25 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| **overall (category-aware)** | 376 | 40 | 24 | 0.904 | 0.940 | 0.922 | 0.933 |
| **binary (any PHI)** | 389 | 27 | 11 | 0.935 | 0.973 | 0.953 | 0.965 |

<!-- benchmark:ner:end -->

The ensemble trades precision for recall: names are now found (recall 0.960)
but a general-purpose spaCy model also tags structured `Label: value` text as
people, so name precision falls to 0.375. Geographic subdivisions barely
improve (recall 0.080). A clinically-tuned NER model would very likely do
better; that has not been measured here.

## MEDDOCAN (Spanish, open, no DUA) — ADR-0009

**Read this whole section before citing the number below.** It is a real
result on real, human-annotated clinical text — not a synthetic corpus —
and it is third-party reproducible with no credentials at all. It is also a
**Spanish-language result**, and Openbtk is an English-first library. This
section exists to make that distinction impossible to miss, not to dress a
Spanish number up as an English accuracy claim.

### Why this corpus, and why now

ADR-0009 records the finding in full; in short: the Harvard DBMI Data Portal
that hosts i2b2/n2c2 has had registration closed to new applicants since
2024-09-06, with no restoration date given (see the section below). Rule 14
still requires a reproducible number before v1.0 ships. MEDDOCAN — the
IberLEF 2019 Spanish clinical de-identification shared task corpus, CC BY
4.0, openly downloadable with no registration — is that number.

MEDDOCAN's own annotation guidelines were built *from* the i2b2
de-identification schema and HIPAA's Safe Harbor categories (Marimon et al.,
2019), extended with GDPR-informed categories HIPAA does not have. The
29-type scheme (22 types occur in the released splits) groups into 8 parent
categories — `NAME`, `PROFESSION`, `LOCATION`, `AGE`, `DATE`, `CONTACT`,
`ID`, `OTHER` — read from the official evaluation script's source
(`PlanTL-GOB-ES/MEDDOCAN-Evaluation-Script`), not reconstructed from the
overview paper's PDF table (an earlier reconstruction attempt mis-placed one
type and was caught only by checking the executable source — the PDF table
layout does not survive automated extraction reliably).

### The mapping to Safe Harbor is Openbtk's own construction

No MEDDOCAN document states a HIPAA crosswalk. `MeddocanDataset` maps 15 of
MEDDOCAN's fine-grained types to a `PHICategory`, following
`N2C2DeidDataset`'s own precedent for internal consistency:

| MEDDOCAN category | Mapped Safe Harbor categories | Unmapped (unscored) |
|---|---|---|
| `NAME` | `name` | — |
| `DATE` | `date` | — |
| `CONTACT` | `phone_number`, `fax_number`, `email`, `url`, `ip_address` | — |
| `LOCATION` | `geographic_subdivision` (street, territory, country) | facility/institution names (`HOSPITAL`, `INSTITUCION`, `CENTRO_SALUD`) — not a Safe Harbor identifier, matching this project's existing treatment of n2c2's own `HOSPITAL`/`ORGANIZATION` types |
| `ID` | `medical_record_number`, `health_plan_beneficiary_number`, `certificate_license_number`, `vehicle_identifier`, `device_identifier`, `biometric_identifier`, `other_unique_identifier` | — |
| `AGE` | — | all of it — Safe Harbor's age identifier covers only ages over 89, which a generic age tag cannot confirm |
| `PROFESSION` | — | all of it — no Safe Harbor analogue |
| `OTHER` | — | sex, "other subject" references — no Safe Harbor analogue |

Unmapped annotations are **counted, never dropped silently**
(`unscored_gold_spans` below) — for MEDDOCAN this is a substantial share of
the corpus, not a rounding error.

### Result: test split, rule recognizer only

Regenerate (downloads the corpus — see the command below):
`python -m openbtk.eval.deid_benchmark --dataset meddocan --path meddocan/test/brat --recognizers rule`

<!-- benchmark:meddocan:start -->
### MEDDOCAN (Spanish de-identification, open) -- recognizers: rule

250 documents; matching: relaxed span overlap (any overlapping detection counts).

| Category | TP | FP | FN | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| account_number | 0 | 6 | 0 | 0.000 | 1.000 | 0.000 | 0.000 |
| certificate_license_number | 0 | 0 | 234 | 1.000 | 0.000 | 0.000 | 0.000 |
| date | 494 | 2 | 117 | 0.996 | 0.809 | 0.893 | 0.840 |
| email | 247 | 2 | 2 | 0.992 | 0.992 | 0.992 | 0.992 |
| fax_number | 0 | 0 | 7 | 1.000 | 0.000 | 0.000 | 0.000 |
| geographic_subdivision | 0 | 0 | 1732 | 1.000 | 0.000 | 0.000 | 0.000 |
| health_plan_beneficiary_number | 188 | 31 | 10 | 0.858 | 0.949 | 0.902 | 0.930 |
| ip_address | 0 | 2 | 0 | 0.000 | 1.000 | 0.000 | 0.000 |
| medical_record_number | 0 | 0 | 283 | 1.000 | 0.000 | 0.000 | 0.000 |
| name | 0 | 0 | 1084 | 1.000 | 0.000 | 0.000 | 0.000 |
| other_unique_identifier | 0 | 0 | 39 | 1.000 | 0.000 | 0.000 | 0.000 |
| phone_number | 0 | 0 | 26 | 1.000 | 0.000 | 0.000 | 0.000 |
| vehicle_identifier | 0 | 1 | 0 | 0.000 | 1.000 | 0.000 | 0.000 |
| **overall (category-aware)** | 929 | 44 | 3534 | 0.955 | 0.208 | 0.342 | 0.247 |
| **binary (any PHI)** | 969 | 4 | 3494 | 0.996 | 0.217 | 0.357 | 0.257 |

1198 ground-truth annotations had no Safe Harbor category and were not scored.
<!-- benchmark:meddocan:end -->

!!! note "Measured before v1.1.1"
    This table was produced with the v1.1.0 rules. v1.1.1 recognizes more phone,
    date and record-number formats, and the table has not been regenerated yet.

### Read the number for what it is

**This is a measurement of an English-tuned rule engine running on Spanish
text, not a measurement of Spanish de-identification done properly.**
`RuleRecognizer`'s patterns target US/English formats: Spanish dates
(`DD/MM/YYYY` vs the US `MM/DD/YYYY`), Spanish national-ID and NHC/NASS
formats, and Spanish phone numbers mostly do not match them at all —
`medical_record_number`, `geographic_subdivision`, `phone_number`,
`certificate_license_number` and `name` all sit at 0.000 recall for exactly
this reason, and the handful of false positives under `account_number`,
`ip_address` and `vehicle_identifier` are the recognizer misreading
Spanish numeric identifiers as something else entirely. `date` and `email`
score well (0.809 and 0.992 recall) because those formats are close enough
to language-independent that the English patterns happen to work.

**No NER result is published here, and none should be assumed.**
`NERRecognizer` hardcodes `en_core_web_sm`, an English-only spaCy model.
Running it on Spanish text would not be a meaningful measurement of
anything — an English NER model has no real capacity to find Spanish names
reliably — so no ensemble number for MEDDOCAN appears in this repository.

A published MEDDOCAN number is useful as exactly one thing: proof that the
harness, the loader and the scoring contract work end-to-end against real,
externally-authored, human-annotated clinical text with no DUA in the way.
It is not evidence about Spanish de-identification quality (the engine was
never built for Spanish) and it is not evidence about English
de-identification quality (the corpus is not English). Anyone wanting either
needs a different measurement than this one.

### Running the MEDDOCAN benchmark yourself

No registration, no DUA, no credentials:

```bash
curl -sL "https://zenodo.org/records/4279323/files/meddocan.zip" -o meddocan.zip
echo "6a09eb975580fdf56bc7041eadc9c921  meddocan.zip" | md5sum -c -   # verify before extracting
unzip -q meddocan.zip
python -m openbtk.eval.deid_benchmark --dataset meddocan \
    --path meddocan/test/brat --recognizers rule \
    --json report.json --markdown report.md
```

The checksum is the one Zenodo's own API reports for this record
(`zenodo.org/api/records/4279323`); verify it before extracting, the same
discipline any downloaded dependency gets. The reports contain counts and
category names only — never document text — so they are safe to share, same
as the n2c2 harness below.

## Running the n2c2 / i2b2 benchmark yourself

**As of this writing, this cannot currently be run by a new applicant.** The
Harvard DBMI Data Portal states, on every n2c2 dataset page
(`portal.dbmi.hms.harvard.edu/projects/n2c2-nlp/`, checked with a browser
user-agent — the host blocks non-browser clients with an HTTP 403 that is
easy to mistake for an outage): "Registration is not open ... at this time."
A Wayback Machine snapshot history places the start of this closure at
2024-09-06, with the page byte-identical since; no restoration date is
given anywhere. CEGS N-GRID 2016 specifically was never obtainable for
outside research at all (a permanent IRB restriction, stated on its own
project page, predating the 2024 closure). See ADR-0009 for the full
finding and its sourcing.

If you already hold the i2b2/n2c2 2014 de-identification data under a Data
Use Agreement from before the closure:

```bash
python -m openbtk.eval.deid_benchmark --dataset n2c2 --path /path/to/n2c2/xml \
    --recognizers rule,ner --json report.json --markdown report.md
```

The reports contain counts and category names only — never document text —
so they are safe to share. The XML reader was written from the published
annotation scheme and **has not been validated against the real corpus**; it
refuses (rather than mis-scores) files whose tag offsets do not match their
text. If it does not read your copy, that is a bug worth reporting.

## Retrieval

`openbtk.eval.retrieval` provides recall@k, MRR and nDCG@k
(`evaluate_retrieval`, `retriever_from`). No retrieval benchmark number is
published: there is no agreed corpus in this repository yet, and rule 14
forbids a number without one.
