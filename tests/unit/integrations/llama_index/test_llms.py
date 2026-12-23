"""OpenBTKLLM against the real llama-index-core LLM contract (complete, chat,
stream_complete, metadata)."""

from __future__ import annotations

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.base.llms.types import (
    ChatMessage,
    ImageBlock,
    MessageRole,
    TextBlock,
)
from llama_index.core.llms import LLM

from openbtk.core.errors import ProviderError
from openbtk.integrations.llama_index import OpenBTKLLM

from .._doubles import EchoLLM


class TestLLM:
    def test_is_a_llama_index_llm(self) -> None:
        assert isinstance(OpenBTKLLM(provider=EchoLLM()), LLM)

    def test_complete_wraps_a_single_user_message(self) -> None:
        llm = EchoLLM()
        out = OpenBTKLLM(provider=llm).complete("hello")
        assert out.text == "HELLO"
        assert [(m.role, m.content) for m in llm.seen] == [("user", "hello")]

    def test_chat_roles_are_mapped_in_order(self) -> None:
        llm = EchoLLM()
        OpenBTKLLM(provider=llm).chat(
            [
                ChatMessage(role=MessageRole.SYSTEM, content="be brief"),
                ChatMessage(role=MessageRole.USER, content="q1"),
                ChatMessage(role=MessageRole.ASSISTANT, content="a1"),
                ChatMessage(role=MessageRole.USER, content="q2"),
            ]
        )
        assert [m.role for m in llm.seen] == ["system", "user", "assistant", "user"]

    def test_chat_returns_an_assistant_message(self) -> None:
        out = OpenBTKLLM(provider=EchoLLM()).chat(
            [ChatMessage(role=MessageRole.USER, content="hi")]
        )
        assert out.message.role == MessageRole.ASSISTANT
        assert out.message.content == "HI"

    def test_stream_complete_yields_chunks(self) -> None:
        chunks = list(OpenBTKLLM(provider=EchoLLM()).stream_complete("abc"))
        assert [c.delta for c in chunks] == ["ABC"]
        assert chunks[-1].text == "ABC"

    def test_metadata_reports_the_provider_name(self) -> None:
        assert OpenBTKLLM(provider=EchoLLM()).metadata.model_name == "EchoLLM"
        assert OpenBTKLLM(provider=EchoLLM()).metadata.is_chat_model is True


class TestRefusals:
    def test_an_unsupported_role_is_refused(self) -> None:
        with pytest.raises(ProviderError, match="tool"):
            OpenBTKLLM(provider=EchoLLM()).chat(
                [ChatMessage(role=MessageRole.TOOL, content="r")]
            )

    def test_image_only_content_is_refused(self) -> None:
        msg = ChatMessage(
            role=MessageRole.USER, blocks=[ImageBlock(url="http://x/y.png")]
        )
        with pytest.raises(ProviderError, match="plain-text"):
            OpenBTKLLM(provider=EchoLLM()).chat([msg])

    def test_text_mixed_with_an_image_block_is_refused_not_flattened(self) -> None:
        msg = ChatMessage(
            role=MessageRole.USER,
            blocks=[TextBlock(text="hi"), ImageBlock(url="http://x/y.png")],
        )
        with pytest.raises(ProviderError, match="plain-text"):
            OpenBTKLLM(provider=EchoLLM()).chat([msg])
