# Tutorials

Twelve Jupyter notebooks, in order. Each one runs **offline**, downloads no model,
uses only synthetic data, and is **executed in CI on every change** — a tutorial
that stopped working would fail the build.

The notebooks need Openbtk 0.7.0 or later (the tagged 0.6.0 that first added them
was never published).

To run them yourself:

```bash
pip install "openbtk[notebooks]"
jupyter lab notebooks/
```

| # | Notebook | You will |
|---|---|---|
| 1 | [Your first pipeline](https://github.com/openbtk/openbtk-core/blob/main/notebooks/01_first_pipeline.ipynb) | load notes, de-identify, section and chunk them; read the run manifest; validate, run and replay from a config |
| 2 | [De-identification](https://github.com/openbtk/openbtk-core/blob/main/notebooks/02_deidentification.ipynb) | see all five transform modes and the audit report, see what the default recognizer misses, and score it on labelled data |
| 3 | [EHR to text](https://github.com/openbtk/openbtk-core/blob/main/notebooks/03_ehr_to_text.ipynb) | load FHIR patients, select a cohort, render a timeline as text, and de-identify it like a note |
| 4 | [Chunking for retrieval](https://github.com/openbtk/openbtk-core/blob/main/notebooks/04_chunking_for_retrieval.ipynb) | compare fixed-size and section-aware chunking on one note |
| 5 | [Retrieval with provenance](https://github.com/openbtk/openbtk-core/blob/main/notebooks/05_rag_with_provenance.ipynb) | index chunks in FAISS, rerank by shared concepts, and answer with a `SourceRef` to every source |
| 6 | [Guardrails and terminology](https://github.com/openbtk/openbtk-core/blob/main/notebooks/06_guardrails_and_terminology.ipynb) | check output for PHI and unsupported claims, and see what a partial vocabulary can and cannot say |
| 7 | [Evaluation](https://github.com/openbtk/openbtk-core/blob/main/notebooks/07_evaluation.ipynb) | measure retrieval, clinical QA accuracy and groundedness, and check the checker |
| 8 | [LangChain and LangGraph](https://github.com/openbtk/openbtk-core/blob/main/notebooks/08_langchain_and_langgraph.ipynb) | use Openbtk components as Runnables, a vector store and a graph node |
| 9 | [LlamaIndex](https://github.com/openbtk/openbtk-core/blob/main/notebooks/09_llama_index.ipynb) | convert chunks and records, wrap a loader and a chunker, and retrieve and answer through LlamaIndex's own interfaces |
| 10 | [CrewAI](https://github.com/openbtk/openbtk-core/blob/main/notebooks/10_crewai.ipynb) | expose de-identification and guardrails as tools a crew's agent can call |
| 11 | [Google ADK](https://github.com/openbtk/openbtk-core/blob/main/notebooks/11_google_adk.ipynb) | run an agent on an Openbtk LLM provider, and add de-identification and guardrails as ADK tools |
| 12 | [A complete agent](https://github.com/openbtk/openbtk-core/blob/main/notebooks/12_complete_agent.ipynb) | run a whole Google ADK agent over de-identified notes, with a cited answer and a check on every reply |

The notebooks stand in for real models with two tiny offline providers (a hashing
"encoder" and an extractive "LLM") that implement Openbtk's real interfaces, so
swapping in a real model changes a line or two. They demonstrate the *plumbing*;
they make no claim about retrieval or answer quality. For the numbers this
project does publish, and what they do not show, see [Benchmarks](benchmarks.md).
