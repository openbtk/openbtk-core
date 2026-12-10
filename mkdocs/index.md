---
description: "openbtk: the open-source toolkit for building reliable biomedical AI applications. PHI de-identification, FHIR, HL7 v2 and OMOP ingestion, RAG with citations, LLM guardrails and run provenance."
---

# Openbtk

**The open-source toolkit for developers building reliable AI applications in healthcare and life sciences.**

Openbtk turns clinical text into model-ready, **de-identified**, **auditable**
inputs — de-identification you can audit and benchmark, and run provenance
every pipeline execution emits automatically. It runs on your laptop or
behind your firewall, works with any LLM provider, and streams corpora far
larger than memory.

!!! note "Status: v0.7 — pre-1.0, real, and honestly scoped"
    Milestones **M1–M10** and most of **M11** are built, tested, and released: core
    framework, de-identification, clinical text, EHR loading, providers and
    retrieval, guardrails and terminology, benchmarks, LangChain interop, the CLI,
    clinical-QA and groundedness evaluation, an API freeze, a security review, and
    twelve further v1.0 requirements. `pip install openbtk` gives you `0.7.2`. See
    [Quick start](quickstart.md). v1.0 itself is not yet claimed -- see the
    [CHANGELOG](https://github.com/openbtk/openbtk-core/blob/main/CHANGELOG.md)
    for what remains and why.

!!! warning "The i2b2/n2c2 benchmark has not been run"
    The harness exists and is tested, but that corpus is
    Data-Use-Agreement-restricted. The published figures are on a synthetic
    corpus, and the default recognizer does not detect names. See
    [Benchmarks](benchmarks.md).

## Why

Building a clinical RAG pipeline means weeks of undifferentiated plumbing: a
note parser, a PHI de-identifier that actually catches MRNs, chunking that
doesn't split the Assessment from the Plan, and an audit trail you'll be
asked for later. Every team rebuilds it. Most get de-identification wrong,
or pay a vendor.

**Nothing open-source addresses the two things that actually gate
deployment: is the PHI really gone, and can you prove what happened.** Those
two are what Openbtk is for.

## Who it's for

Anyone building AI on clinical or biomedical data:

- **Developers** wiring patient data into applications, with ready loaders for
  FHIR R4, HL7 v2 and OMOP CDM instead of hand-written parsers.
- **Data scientists** turning clinical notes and EHR exports into
  de-identified, model-ready datasets.
- **AI/ML and GenAI engineers** building RAG and LLM applications that keep
  identifiers out of prompts, cite their sources and run healthcare guardrails.
- **Researchers** in clinical informatics and biomedical NLP who need
  reproducible pipelines, with a record of what ran on which data.
- **Health IT, data platform, privacy and governance teams** in hospitals,
  life sciences and health tech who need to show where patient data went.

## What's built

- **A registry-driven component framework** — loaders, preprocessors,
  chunkers, guardrails and more, addressed by a permanent string key
  (`<category>.<scope>.<name>`), config-driven rather than import-driven.
- **De-identification you can audit and benchmark** — a rule-based
  recognizer plus an optional spaCy-based NER recognizer, combined by an
  ensemble with checked-in, measured F1 numbers (0.933 default, 0.922 with
  the full ensemble).
- **A clinical text modality** — loaders, section segmentation, and
  section-aware chunking that never splits mid-section.
- **A streaming pipeline executor with real provenance** — every run emits
  a `RunManifest`: per-step record counts, component identity, guardrail
  outcomes, and a content digest for each input source.
- **Streaming, not in-memory** — 10,000,000 synthetic notes streamed
  through the full four-stage pipeline at 0.074 GB peak RSS, measured.
- **EHR loading** — FHIR R4 and OMOP into one `PatientRecord` schema, with
  timelines, cohorts, and a serializer bridging EHR to clinical text.
- **Providers and retrieval** — LLM and embedding providers behind one
  interface with an off-site policy guard; FAISS, Chroma and Qdrant stores;
  concept reranking; a RAG pipeline with source provenance.
- **Guardrails and terminology** — PHI-leakage, terminology, groundedness
  and EHR checks; a terminology service with a bundled ICD-10-CM subset.
- **Evaluation and interop** — [reproducible benchmarks](benchmarks.md),
  retrieval metrics, and an optional [LangChain / LangGraph
  adapter](langchain.md).

See the [project README](https://github.com/openbtk/openbtk-core) and
[CHANGELOG](https://github.com/openbtk/openbtk-core/blob/main/CHANGELOG.md)
for the full, dated record of what has shipped.

## Where to go next

- [Quick start](quickstart.md) — install and run a real pipeline.
- [Tutorials](tutorials.md) — eight notebooks, run offline and executed in CI.
- Guides — [clinical text](guides/clinical-text.md),
  [de-identification](guides/deidentification.md), [EHR](guides/ehr.md),
  [evaluation](guides/evaluation.md), the [command line](guides/cli.md) and
  [LangChain](langchain.md). Every code example on them is executed by a test.
- [Benchmarks](benchmarks.md) — every published number, how to reproduce it, and
  what has not been measured.
- [API reference](api/core.md) — generated from the source docstrings, so it
  never claims more than what actually ships.
