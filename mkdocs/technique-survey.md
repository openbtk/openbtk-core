# Technique Survey (roadmap 12.1.1)

A tracked shortlist of open-source implementations for each clinical-text
processing stage M12.1 plans to make selectable by registry key, with licence
and maintenance status recorded so a licensing or abandonment problem is
caught before a registry key ships against it, not after. Checked 2026-12-20.

Openbtk is Apache-2.0. A copyleft dependency (GPL, AGPL, LGPL, SSPL) or a
source-available licence with usage restrictions (e.g. Elastic License 2.0)
is a blocker unless explicitly accepted by the maintainer for a specific,
clearly-bounded reason — never a default pick. "Net-new" below means the
technique has no adequate existing package to wrap (rule 7); the
implementation is still thin, over an existing lower-level dependency
(numpy, an embedding provider, a tokenizer), not reinvented from scratch.

## Chunkers

| Technique | Library / reference design | Licence | Maintenance | Notes |
|---|---|---|---|---|
| Recursive-character | Algorithm reference: `langchain-text-splitters` `RecursiveCharacterTextSplitter` | MIT (reference only) | Actively maintained | Net-new: the separator-cascade algorithm is simple enough to reimplement directly rather than depend on a LangChain package for it |
| Token-bounded sliding window | — | N/A | N/A | Net-new: a windowing loop over whichever tokenizer backend is selected |
| Sentence-window | — | Inherits the chosen sentence segmenter's licence | Inherits segmenter's status | Net-new windowing logic over a Tokenizers-section segmenter |
| Hierarchical / parent-document | Reference design: LangChain `ParentDocumentRetriever`, LlamaIndex `HierarchicalNodeParser` + `AutoMergingRetriever` | Both MIT (reference only) | Both active | Net-new: reimplement the parent/child indexing pattern; we wrap neither framework, per ADR-0001's reasoning |
| Semantic — percentile boundary | Reference design: LangChain `SemanticChunker` (`langchain_experimental`) | MIT | `langchain_experimental` maintenance is weaker than core `langchain` | Net-new: reimplement the percentile-distance-threshold logic directly over any embedding provider rather than depend on `langchain_experimental` |
| Semantic — gradient boundary | Same reference design, `breakpoint_threshold_type="gradient"` | MIT | Same as above | Net-new: `np.gradient` over distances, then percentile — numpy is already a core dependency |
| Proposition-based | Source paper "Dense X Retrieval" (EMNLP 2024); reference repo `chentong0/factoid-wiki` | **Unconfirmed licence** | Academic artifact, not a maintained package | **Needs a second look.** No ready-to-use package exists; "Propositionizer" is a fine-tuned Flan-T5-large, so this is an LLM-extraction feature decision, not a thin wrap. Verify the repo's actual licence before reusing any of its code |
| Late chunking | Reference repo `jina-ai/late-chunking` | **Unconfirmed licence** | No confirmed recent activity | **Needs a second look.** Reimplement directly over `transformers`/`sentence-transformers` (tokenize whole document, embed, pool per chunk afterward) rather than depend on the reference repo |
| Structure-aware (Markdown/XML/CDA) | Reference design: `langchain-text-splitters` `MarkdownHeaderTextSplitter` | MIT (reference only) | Actively maintained | Net-new: header-splitting is simple to reimplement; CDA (clinical XML) has no existing package at all — net-new, informed by the general XML/Markdown pattern |

## Tokenizers

| Technique | Library to wrap | Licence | Maintenance | Notes |
|---|---|---|---|---|
| HuggingFace fast (WordPiece/BPE/SentencePiece/Unigram) | `tokenizers` | Apache-2.0 | Active | Clean wrap target, already an implicit dependency via `transformers` |
| `tiktoken` BPE | `tiktoken` | MIT | Active, slower release cadence than `tokenizers` but no abandonment signal | Safe to wrap |
| Clinical-aware | `scispacy` | Code Apache-2.0; **pretrained models separately licensed** (e.g. `en_core_sci_md` is CC-BY-SA-3.0) | Active (already a dependency) | Don't vendor models — code and model licences differ |
| Clinical-aware | `medspacy` | MIT | **Stale**: latest release 1.3.1, Nov 2024, no confirmed activity since | Already a dependency; acceptable to keep wrapping, re-check before any major version bump |
| Biomedical sentence segmentation | `pysbd` | MIT | Activity unconfirmed past 0.3.4 | Licence safe; confirm cadence directly before depending |
| Biomedical sentence segmentation | `syntok` | MIT | Activity unconfirmed past 1.4.1 | Licence safe |
| Biomedical sentence segmentation | `PyRuSH` | MIT | **Bus-factor flag**: single-maintainer project, conflicting last-commit signals across sources | Purpose-built for clinical notes (ships a spaCy/medspaCy sentencizer) — exactly the right fit, but verify activity directly before committing |

## Preprocessors

| Technique | Library to wrap | Licence | Maintenance | Notes |
|---|---|---|---|---|
| Abbreviation expansion | `scispacy` `AbbreviationDetector` | Apache-2.0 | Active (already a dependency) | Thin adapter |
| Negation (NegEx) | `negspacy` | Unconfirmed — verify LICENSE before adoption | Unclear | Standard NegEx as a spaCy pipe |
| Assertion/negation (ConText) | `medspacy.context` | MIT | **Stale**, same Nov 2024 flag as medspaCy above | Alternates `pyConTextNLP` (non-SPDX licence tag seen) and `cycontext` (unchecked) both need direct LICENSE verification |
| Near-duplicate removal (MinHash/LSH) | `datasketch` | Unconfirmed from this pass | Unclear | Verify LICENSE file directly before adopting |
| Unicode normalisation | `ftfy` | Apache-2.0 | Conflicting activity signals | Verify directly |
| Unicode normalisation (transliteration) | ~~`Unidecode`~~ | **GPL-2.0(+) — BLOCKED.** Confirmed via [Snyk](https://snyk.io/advisor/python/unidecode), [Debian](https://sources.debian.org/copyright/license/unidecode/1.0.23-1), [Arch Linux](https://archlinux.org/packages/extra/any/python-unidecode/) | — | Use `text-unidecode` (Artistic License/permissive) instead — the upstream project's own README recommends it as the non-GPL option |
| Unicode normalisation (combined) | `clean-text` | Apache-2.0 | — | Wraps `ftfy` + optional unidecode; install **without** the `[gpl]` extra (falls back to stdlib `unicodedata.normalize`) to avoid pulling in GPL code |
| Boilerplate/template stripping | `trafilatura` | **Apache-2.0 from v1.8.0+ only; GPLv3+ before that.** Confirmed via [PyPI](https://pypi.org/project/trafilatura/1.8.0) and project changelog | Active, 2023 benchmark winner | **Must pin `>=1.8.0`** or the dependency is GPL |
| Boilerplate stripping (fallback) | `jusText` | BSD-2-Clause | — | Used internally by trafilatura as its own fallback |
| Boilerplate stripping (alt) | `boilerpy3` | Apache-2.0 | Unmaintained since Nov 2023 (a fork, `ripit`, exists citing exactly that reason) | Lower priority than trafilatura |

## Feature extraction and analysis

| Technique | Library to wrap | Licence | Maintenance | Notes |
|---|---|---|---|---|
| TF-IDF | scikit-learn | BSD-3-Clause | Excellent | No concerns |
| BM25 | `bm25s` | MIT | Active | Prefer over `rank_bm25` (infrequently maintained). Distinct from `openbtk.retrieval.hybrid.BM25Index`, which serves RAG retrieval, not a clinical-text feature |
| UMLS concept featurisation | QuickUMLS (via the `medspacy-quickumls` fork; original `georgetown-ir-lab/QuickUMLS` stale since 2020) | MIT (fork) | Fork active, original stale | Separately requires a UMLS licence from NLM — a data-access gate, same pattern as the project's existing UMLS usage, not a code-licence problem |
| UMLS concept featurisation (alt) | MedCAT | **Elastic License 2.0 — source-available, not OSI-approved, restricts hosted-service offerings.** Flag for a deliberate maintainer decision, never a default | Active | Do not depend on by default |
| Readability metrics | `textstat` | MIT | Healthy | Recommended |
| Topic modelling | `BERTopic` | MIT | Healthy | Recommended primary; check its own sub-dependencies (`umap-learn`, `hdbscan`) before final adoption |
| Topic modelling (alt) | `gensim` | **LGPL-2.1 — copyleft.** Needs an explicit maintainer sign-off, not an automatic pass | Stable maintenance mode, bugfixes only | Do not default to this |

## NLP algorithms

| Technique | Library to wrap | Licence | Maintenance | Notes |
|---|---|---|---|---|
| NER (existing) | `scispacy` | Apache-2.0 | Active | Already a dependency |
| NER (clinical) | `medspacy` | MIT | Stale, same Nov 2024 flag | — |
| NER (biomedical) | Stanza biomedical/clinical packages | Apache-2.0 | Active, 2026 releases | Good candidate |
| NER (zero-shot) | GLiNER | Apache-2.0 (framework) | Active | **Per-checkpoint licence varies** — some models are CC-BY-NC-4.0 (non-commercial). Document licence at the model level, never blanket-approve at the library level |
| Relation extraction | `kindred` | MIT | Unclear/possibly stale | Verify current activity before committing |
| Relation extraction (alt) | LLM-IE | Unconfirmed | Newer (2025 JAMIA Open paper), prompt-based | Check repo licence before adoption |
| Assertion classification | `medspacy.context` / `cycontext` | Same as ConText above | Same staleness flag | Same component covers assertion and negation |
| Entity linking | `scispacy` `EntityLinker` (UMLS/MeSH) | Apache-2.0 | Active | Recommended primary |
| Entity linking (alt) | MedCAT | Elastic License 2.0 | Active | Same flag as above |

## Summary

**Safe to proceed on now:** `tokenizers`, `tiktoken`, scispaCy (abbreviation
detection, NER, entity linking — already a dependency), Stanza biomedical NER,
scikit-learn TF-IDF, `bm25s`, `textstat`, `BERTopic` (pending its own
sub-dependency check), `trafilatura` pinned `>=1.8.0`, `jusText`, `clean-text`
without the `[gpl]` extra, and every LangChain/LlamaIndex-reference-design
chunker (we reimplement the algorithm, not depend on the framework).

**Blocked outright:** `Unidecode` (GPL-2.0+) — use `text-unidecode` instead.

**Needs a maintainer decision before use, not a default pick:** `gensim`
(LGPL-2.1), MedCAT (Elastic License 2.0).

**Needs direct LICENSE/activity verification before a registry key ships
against it** (conflicting or unconfirmed signals this pass): `negspacy`,
`pyConTextNLP`, `cycontext`, `datasketch`, `ftfy`, `pysbd`, `syntok`,
`PyRuSH` (also a bus-factor flag), `kindred`, LLM-IE.

**Needs a build decision, not a wrap decision:** proposition-based chunking
and late chunking both have no usable licensed package — either reimplement
directly over an existing dependency (recommended) or treat as a larger,
model-dependent feature.
