"""An Openbtk LLM provider as a ``llama_index.core`` ``CustomLLM``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata,
    MessageRole,
    TextBlock,
)
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback

from openbtk.core.base import BaseLLMProvider  # noqa: TC001 -- pydantic field type
from openbtk.core.errors import ProviderError
from openbtk.core.schemas import Message

if TYPE_CHECKING:
    from collections.abc import Sequence

_ROLE_MAP: dict[MessageRole, Literal["system", "user", "assistant"]] = {
    MessageRole.SYSTEM: "system",
    MessageRole.USER: "user",
    MessageRole.ASSISTANT: "assistant",
}


def _to_openbtk(messages: Sequence[ChatMessage]) -> list[Message]:
    converted: list[Message] = []
    for m in messages:
        role = _ROLE_MAP.get(m.role)
        if role is None:
            raise ProviderError(
                f"OpenBTKLLM cannot send a {m.role.value!r} message: Openbtk "
                "providers take only system/user/assistant messages.",
                context={"role": m.role.value},
            )
        if not all(isinstance(block, TextBlock) for block in m.blocks):
            raise ProviderError(
                "OpenBTKLLM accepts only plain-text message content, not "
                "multi-part content blocks.",
                context={"role": m.role.value},
            )
        converted.append(Message(role=role, content=m.content or ""))
    return converted


class OpenBTKLLM(CustomLLM):
    """Expose a ``BaseLLMProvider`` as a LlamaIndex ``LLM``.

    Only system, user and assistant messages with plain-text content are
    supported -- anything else raises ``ProviderError`` rather than being
    flattened into a lossy prompt. ``chat()`` is overridden directly (rather
    than relying on ``CustomLLM``'s default of building a chat out of
    ``complete()``) so a provider's own multi-turn handling is used, the same
    choice the LangChain adapter makes for ``_generate``. ``complete()`` wraps
    a single user message for callers that only have a prompt string.

    Construct it with ``provider=`` -- the ``BaseLLMProvider`` to wrap (a
    pydantic field, as every LlamaIndex LLM's parameters are).

    Example:
        >>> from openbtk.core.base import BaseLLMProvider
        >>> from openbtk.core.schemas import LLMResponse
        >>> class Echo(BaseLLMProvider):
        ...     sends_data_offsite = False
        ...     def generate(self, prompt, **kw): return LLMResponse(text=prompt)
        ...     def stream(self, prompt, **kw): yield prompt
        ...     def chat(self, messages, **kw):
        ...         return LLMResponse(text=messages[-1].content.upper())
        >>> OpenBTKLLM(provider=Echo()).complete("hi").text
        'HI'
    """

    provider: BaseLLMProvider

    @classmethod
    def class_name(cls) -> str:
        return "OpenBTKLLM"

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            is_chat_model=True,
            model_name=self.provider.registry_key or type(self.provider).__name__,
        )

    @llm_completion_callback()
    def complete(
        self,
        prompt: str,
        formatted: bool = False,  # noqa: ARG002 -- LlamaIndex's signature
        **kwargs: Any,
    ) -> CompletionResponse:
        response = self.provider.chat([Message(role="user", content=prompt)], **kwargs)
        return CompletionResponse(text=response.text)

    @llm_completion_callback()
    def stream_complete(
        self,
        prompt: str,
        formatted: bool = False,  # noqa: ARG002 -- LlamaIndex's signature
        **kwargs: Any,
    ) -> CompletionResponseGen:
        for piece in self.provider.stream(prompt, **kwargs):
            yield CompletionResponse(text=piece, delta=piece)

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        response = self.provider.chat(_to_openbtk(messages), **kwargs)
        return ChatResponse(
            message=ChatMessage(role=MessageRole.ASSISTANT, content=response.text)
        )
