---
description: "Use openbtk with Google ADK: an LLM provider as a BaseLlm, de-identification and guardrails as FunctionTools, outcomes recorded in session state."
---

# Google ADK

Openbtk does not depend on Google ADK and does not fork it (ADR-0011).
Interoperation goes through `openbtk.integrations.google_adk`, which is the
only package in Openbtk allowed to import it -- that confinement is an
architectural property, not an installation one. `google-adk` ships
unconditionally with:

```bash
pip install openbtk  # an LLM provider, plus de-identification and guardrails, for ADK
```

If `google-adk` is ever missing from an environment that should have it (a
broken or manually trimmed install), importing the adapter raises a
`MissingDependencyError` pointing at reinstalling openbtk, and nothing else
in Openbtk is affected. CI checks both halves: the adapter is tested against
the real `google-adk`, and the rest of the suite is proven to never import it
(`test-no-google-adk` installs everything, then explicitly uninstalls it to
construct that state).

Unlike the LangChain/LlamaIndex adapters' confinement, this one is **not**
also backed by a static import-linter contract: import-linter can only
forbid a whole top-level external package, never a dotted submodule, and
`google.adk` shares the `google` namespace package with `google.genai`,
which `openbtk.llms.vertex` already imports unconditionally elsewhere.
Confinement here is enforced by a runtime import-blocking test instead
(`tests/packaging/test_google_adk_isolation.py`) plus the CI job above.

Roadmap task 12.2.5 names three pieces -- agents, tools, session state --
covered by three classes:

| Openbtk | Google ADK | Notes |
|---|---|---|
| `BaseLLMProvider` | `BaseLlm` (`OpenBTKLlm`) | any model openbtk already wraps, as an `LlmAgent`'s model |
| `DeidEngine` | `FunctionTool` (`OpenBTKDeidentifyTool`) | mode/recall bias/recognizers are fixed at construction, not a call-time argument |
| `GuardrailPipeline` | `FunctionTool` (`OpenBTKGuardrailTool`) | runs one or more guardrails in order; never rewrites the payload |

Both tools also record their outcome into `tool_context.state`, under a
colon-namespaced key (`openbtk:last_deid_report`, `openbtk:last_guardrail_result`)
-- ADK's own session-state mechanism, so a later tool or agent in the same
session can see that a payload was already de-identified or already checked.

!!! warning "A guardrail tool reports; it never rewrites"
    `OpenBTKGuardrailTool` never silently cleans up a failed payload. It
    returns whether each guardrail passed so an agent (or its own
    orchestration logic) can decide what to do next.

## Running an agent on an openbtk LLM provider

```python
import asyncio
import contextlib
import io

from google.adk.models.llm_request import LlmRequest
from google.genai import types

from openbtk.integrations.google_adk import OpenBTKLlm
from openbtk.llms.vertex import VertexAIProvider

with contextlib.redirect_stdout(io.StringIO()):  # registry logging
    llm = OpenBTKLlm(
        model="openbtk", provider=VertexAIProvider(model="gemini-2.0-flash")
    )

request = LlmRequest(
    contents=[types.Content(role="user", parts=[types.Part(text="hi")])]
)


async def run() -> str:
    responses = [r async for r in llm.generate_content_async(request)]
    return responses[0].content.parts[0].text


# `llm` can be handed straight to `google.adk.agents.LlmAgent(model=llm, ...)`;
# calling generate_content_async directly here just shows the contract it
# implements without needing network access or an API key for this example.
assert asyncio.iscoroutinefunction(run)
```

`OpenBTKLlm` only accepts plain-text, user/model turns -- function calls,
inline data, or other multi-part content raise `ProviderError` rather than
being silently flattened into a lossy prompt. It is always internally
non-streaming: a provider's own `stream()` takes a single prompt, not a
multi-turn conversation, so there is no faithful way to stream a multi-turn
ADK request through it -- `generate_content_async` yields exactly one
complete, non-partial response regardless of ADK's `stream` flag, a valid
minimal implementation of the streaming contract.

## De-identifying text as an ADK tool

```python
import contextlib
import io

from openbtk.deid import DeidEngine, DeidMode
from openbtk.integrations.google_adk import OpenBTKDeidentifyTool

with contextlib.redirect_stdout(io.StringIO()):  # registry logging
    tool = OpenBTKDeidentifyTool(engine=DeidEngine(mode=DeidMode.TAG))

assert tool.name == "deidentify_clinical_text"
# tool_context is excluded from the schema an LLM sees -- ADK supplies it itself.
declaration = tool._get_declaration().model_dump(exclude_none=True)
# google-adk 1.x fills "parameters"; 2.x fills "parameters_json_schema".
schema = declaration.get("parameters") or declaration["parameters_json_schema"]
assert set(schema["properties"]) == {"text", "patient_id"}
```

`result["report"]` (returned by the wrapped function, and also written to
`tool_context.state["openbtk:last_deid_report"]`) is a `DeidReport`,
serialised -- entity counts and a residual-risk estimate, never the detected
values themselves (docs/06_SECURITY_COMPLIANCE.md).

## Checking an agent's own output against guardrails

```python
import contextlib
import io

from openbtk.guardrails.phi_leakage import PHILeakageGuardrail
from openbtk.guardrails.pipeline import GuardrailPipeline
from openbtk.integrations.google_adk import OpenBTKGuardrailTool

with contextlib.redirect_stdout(io.StringIO()):  # registry logging
    tool = OpenBTKGuardrailTool(pipeline=GuardrailPipeline([PHILeakageGuardrail()]))

assert tool.name == "check_guardrails"
declaration = tool._get_declaration().model_dump(exclude_none=True)
schema = declaration.get("parameters") or declaration["parameters_json_schema"]
assert set(schema["properties"]) == {"payload"}
```

Compose several guardrails in one `GuardrailPipeline` to check more than one
policy per call -- `short_circuit=False` (the pipeline's own constructor
argument) runs every guardrail for a complete report instead of stopping at
the first `BLOCK`.

## Adding a tool to an agent

Either tool is a real `google.adk.tools.FunctionTool`, so it attaches to an
`LlmAgent` the same way any other ADK tool does:

```python
from google.adk.agents import LlmAgent

agent = LlmAgent(
    name="clinical_note_reviewer",
    model="gemini-2.0-flash",
    tools=[tool],
)
```

## Limits worth knowing

* Both tools' schemas are generated by ADK itself from the wrapped method's
  own type hints and docstring -- there is no separate schema to keep in
  sync by hand.
* Neither tool changes where data goes. A `DeidEngine` or `GuardrailPipeline`
  built with an offsite-capable component is still that component's own
  policy to enforce, not something wrapping it in a tool can loosen.
* Session-state keys are colon-namespaced (`openbtk:...`), which ADK treats
  as bypassing a host app's own `state_schema` validation, and bare
  (unprefixed) keys are session-scoped -- visible for the rest of the
  current session, not persisted forever and not leaked to other sessions.
