"""An Openbtk LLM provider as a ``google.adk`` ``BaseLlm``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from openbtk.core.base import BaseLLMProvider  # noqa: TC001 -- pydantic field type
from openbtk.core.errors import ProviderError
from openbtk.core.schemas import Message

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from google.adk.models.llm_request import LlmRequest

_ROLE_MAP: dict[str, str] = {"user": "user", "model": "assistant"}


def _is_plain_text_part(part: types.Part) -> bool:
    return part.text is not None and not part.model_dump(
        exclude={"text"}, exclude_none=True
    )


def _content_text(content: types.Content) -> str:
    parts = content.parts or []
    if not all(_is_plain_text_part(p) for p in parts):
        raise ProviderError(
            "OpenBTKLlm accepts only plain-text content parts, not function "
            "calls, inline data, or other multi-part content.",
            context={"role": content.role or "user"},
        )
    return "".join(p.text or "" for p in parts)


def _to_openbtk(contents: list[types.Content]) -> list[Message]:
    converted: list[Message] = []
    for content in contents:
        role = _ROLE_MAP.get(content.role or "user")
        if role is None:
            raise ProviderError(
                f"OpenBTKLlm cannot send a {content.role!r} turn: Openbtk "
                "providers take only user/model turns.",
                context={"role": content.role or ""},
            )
        converted.append(Message(role=role, content=_content_text(content)))
    return converted


def _system_text(instruction: object) -> str | None:
    if instruction is None:
        return None
    if isinstance(instruction, str):
        return instruction
    if isinstance(instruction, types.Content):
        return _content_text(instruction)
    raise ProviderError(
        "OpenBTKLlm accepts only a plain string or text-only Content as a "
        "system instruction.",
        context={"instruction_type": type(instruction).__name__},
    )


class OpenBTKLlm(BaseLlm):
    """Expose a ``BaseLLMProvider`` as a Google ADK ``BaseLlm``.

    Only user/model turns with plain-text content are supported --
    function calls, inline data, or other multi-part content raise
    ``ProviderError`` rather than being flattened into a lossy prompt, the
    same "refused, not flattened" choice the LangChain and LlamaIndex
    adapters make for their own LLM bridges.

    Always non-streaming internally: a provider's own ``stream()`` takes a
    single prompt, not a multi-turn conversation (``openbtk.core.base.
    BaseLLMProvider``), so there is no faithful way to stream a multi-turn
    ADK request through it. ``generate_content_async`` yields exactly one
    complete, non-partial ``LlmResponse`` regardless of ``stream`` -- a
    valid minimal implementation of the streaming contract, just without
    progressive token-by-token display.

    Construct it with ``provider=`` -- the ``BaseLLMProvider`` to wrap (a
    pydantic field, as every ADK ``BaseLlm``'s parameters are). ``model=``
    is informational only (ADK requires it on every ``BaseLlm``); it plays
    no part in routing the request, which always goes to ``provider``.

    Example:
        >>> import asyncio
        >>> from google.adk.models.llm_request import LlmRequest
        >>> from google.genai import types
        >>> from openbtk.core.base import BaseLLMProvider
        >>> from openbtk.core.schemas import LLMResponse
        >>> class Echo(BaseLLMProvider):
        ...     sends_data_offsite = False
        ...     def generate(self, prompt, **kw): return LLMResponse(text=prompt)
        ...     def stream(self, prompt, **kw): yield prompt
        ...     def chat(self, messages, **kw):
        ...         return LLMResponse(text=messages[-1].content.upper())
        >>> llm = OpenBTKLlm(model="openbtk", provider=Echo())
        >>> request = LlmRequest(
        ...     contents=[types.Content(role="user", parts=[types.Part(text="hi")])]
        ... )
        >>> async def run():
        ...     responses = [r async for r in llm.generate_content_async(request)]
        ...     return responses[0].content.parts[0].text
        >>> asyncio.run(run())
        'HI'
    """

    provider: BaseLLMProvider

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream  # always answered as one complete response -- see docstring
        messages: list[Message] = []
        system_text = _system_text(llm_request.config.system_instruction)
        if system_text is not None:
            messages.append(Message(role="system", content=system_text))
        messages.extend(_to_openbtk(llm_request.contents))
        response = self.provider.chat(messages)
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=response.text)]),
            partial=False,
        )
