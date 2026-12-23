"""OpenBTKLlm against the real google.adk.models.base_llm.BaseLlm contract."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("google.adk")

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from openbtk.core.errors import ProviderError
from openbtk.integrations.google_adk import OpenBTKLlm

from .._doubles import EchoLLM


def _text_content(role: str, text: str) -> types.Content:
    return types.Content(role=role, parts=[types.Part(text=text)])


def _request(*contents: types.Content, system: str | None = None) -> LlmRequest:
    request = LlmRequest(contents=list(contents))
    if system is not None:
        request.config.system_instruction = system
    return request


def _run(llm: OpenBTKLlm, request: LlmRequest) -> list[object]:
    async def _collect() -> list[object]:
        return [r async for r in llm.generate_content_async(request)]

    return asyncio.run(_collect())


class TestOpenBTKLlm:
    def test_is_a_google_adk_base_llm(self) -> None:
        assert isinstance(OpenBTKLlm(model="openbtk", provider=EchoLLM()), BaseLlm)

    def test_generate_content_async_echoes_through_the_provider(self) -> None:
        llm = OpenBTKLlm(model="openbtk", provider=EchoLLM())
        responses = _run(llm, _request(_text_content("user", "hi")))
        assert len(responses) == 1
        assert responses[0].partial is False
        assert responses[0].content.parts[0].text == "HI"

    def test_system_instruction_is_sent_as_a_system_message(self) -> None:
        llm = OpenBTKLlm(model="openbtk", provider=EchoLLM())
        provider = llm.provider
        _run(llm, _request(_text_content("user", "hi"), system="be nice"))
        assert provider.seen[0].role == "system"
        assert provider.seen[0].content == "be nice"

    def test_model_role_maps_to_assistant(self) -> None:
        llm = OpenBTKLlm(model="openbtk", provider=EchoLLM())
        provider = llm.provider
        _run(
            llm,
            _request(
                _text_content("user", "hi"),
                _text_content("model", "hello"),
                _text_content("user", "how are you"),
            ),
        )
        assert [m.role for m in provider.seen] == ["user", "assistant", "user"]

    def test_a_function_call_part_raises_provider_error_instead_of_flattening(
        self,
    ) -> None:
        content = types.Content(
            role="user", parts=[types.Part(function_call=types.FunctionCall(name="f"))]
        )
        llm = OpenBTKLlm(model="openbtk", provider=EchoLLM())
        with pytest.raises(ProviderError):
            _run(llm, _request(content))

    def test_an_unknown_role_raises_provider_error(self) -> None:
        llm = OpenBTKLlm(model="openbtk", provider=EchoLLM())
        with pytest.raises(ProviderError):
            _run(llm, _request(_text_content("system", "nope")))

    def test_ignores_the_stream_flag_and_always_yields_one_complete_response(
        self,
    ) -> None:
        llm = OpenBTKLlm(model="openbtk", provider=EchoLLM())

        async def _collect() -> list[object]:
            return [
                r
                async for r in llm.generate_content_async(
                    _request(_text_content("user", "hi")), stream=True
                )
            ]

        responses = asyncio.run(_collect())
        assert len(responses) == 1
        assert responses[0].partial is False
