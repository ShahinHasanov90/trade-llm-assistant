"""Provider tests that never touch the network."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from tests.conftest import RecordingSleep
from trade_assistant.http_client import RetryingClient, RetryPolicy, UpstreamError
from trade_assistant.providers.anthropic_provider import AnthropicProvider
from trade_assistant.providers.base import LlmProvider, Message, ToolSpec
from trade_assistant.providers.fake import FakeLlmProvider
from trade_assistant.providers.local_llama import LocalLlamaProvider, parse_chat_completion
from trade_assistant.providers.openai_provider import OpenAIProvider

COMPLETION: dict[str, Any] = {
    "choices": [
        {
            "finish_reason": "tool_calls",
            "message": {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {"name": "hs_lookup", "arguments": '{"code": "640391"}'},
                    },
                    {"id": "call-2", "function": {"name": "broken", "arguments": "{not json"}},
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
}


async def test_llama_provider_posts_openai_payload_and_parses_tools() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=COMPLETION)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as raw:
        provider = LocalLlamaProvider(RetryingClient(raw), base_url="http://llama.test/")
        resp = await provider.complete(
            system="sys",
            messages=[Message(role="user", content="hi")],
            tools=[ToolSpec(name="hs_lookup", description="d", parameters={"type": "object"})],
        )
        await provider.aclose()

    assert str(seen[0].url) == "http://llama.test/v1/chat/completions"
    body = json.loads(seen[0].content)
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][1] == {"role": "user", "content": "hi"}
    assert body["tools"][0]["function"]["name"] == "hs_lookup"
    assert body["stream"] is False
    assert resp.text == ""
    assert [tc.name for tc in resp.tool_calls] == ["hs_lookup", "broken"]
    assert resp.tool_calls[0].arguments == {"code": "640391"}
    assert resp.tool_calls[1].arguments == {}
    assert resp.usage.total_tokens == 18
    assert resp.finish_reason == "tool_calls"


async def test_llama_provider_retries_then_raises_upstream() -> None:
    calls = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        calls[0] += 1
        return httpx.Response(503)

    sleep = RecordingSleep()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as raw:
        http = RetryingClient(raw, RetryPolicy(max_attempts=3, jitter=0.0), sleep=sleep)
        provider = LocalLlamaProvider(http)
        with pytest.raises(UpstreamError):
            await provider.complete(system="s", messages=[])
    assert calls[0] == 3
    assert sleep.delays == [0.5, 1.0]


async def test_llama_provider_rejects_non_object_body() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[1, 2]))
    ) as raw:
        with pytest.raises(UpstreamError, match="Unexpected response type"):
            await LocalLlamaProvider(RetryingClient(raw)).complete(system="s", messages=[])


def test_parse_chat_completion_rejects_malformed() -> None:
    with pytest.raises(UpstreamError):
        parse_chat_completion({"choices": []})


async def test_fake_provider_satisfies_protocol_and_records_calls() -> None:
    fake = FakeLlmProvider(responses=[])
    assert isinstance(fake, LlmProvider)
    resp = await fake.complete(system="s", messages=[Message(role="user", content="q")])
    assert resp.text == "(no scripted response)"
    assert fake.calls[0]["messages"][0]["content"] == "q"
    await fake.aclose()


@pytest.mark.parametrize("cls", [OpenAIProvider, AnthropicProvider])
async def test_sdk_providers_require_api_key(
    cls: type[OpenAIProvider] | type[AnthropicProvider], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    provider = cls()
    assert isinstance(provider, LlmProvider)
    with pytest.raises(RuntimeError, match="API_KEY is not set"):
        await provider.complete(system="s", messages=[])
    await provider.aclose()  # no client created: must be a no-op


class _Recorder:
    """Stands in for an SDK resource method: records kwargs, returns a canned object."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.result


class _FakeSdkClient:
    def __init__(self, **resources: Any) -> None:
        self.__dict__.update(resources)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


async def test_anthropic_provider_payload_and_parsing_with_stub_sdk() -> None:
    message = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="Rate is 0% "),
            SimpleNamespace(type="tool_use", id="tu-1", name="hs_lookup", input={"code": "6403"}),
        ],
        usage=SimpleNamespace(input_tokens=5, output_tokens=3),
        stop_reason="tool_use",
    )
    recorder = _Recorder(message)
    client = _FakeSdkClient(messages=recorder)
    provider = AnthropicProvider(api_key="unused")
    provider._client = client

    resp = await provider.complete(
        system="sys",
        messages=[
            Message(role="system", content="dropped"),
            Message(role="user", content="q"),
            Message(role="tool", content="{}", name="hs_lookup", tool_call_id="tu-0"),
        ],
        tools=[ToolSpec(name="hs_lookup", description="d", parameters={"type": "object"})],
    )

    assert recorder.kwargs["model"] == "claude-3-5-sonnet-latest"
    assert recorder.kwargs["system"] == "sys"
    # Current Claude models reject sampling params: none sent unless configured.
    assert "temperature" not in recorder.kwargs
    assert [m["role"] for m in recorder.kwargs["messages"]] == ["user", "user"]
    assert recorder.kwargs["tools"][0]["input_schema"] == {"type": "object"}
    assert resp.text == "Rate is 0% "
    assert resp.tool_calls[0].arguments == {"code": "6403"}
    assert resp.usage.total_tokens == 8
    assert resp.finish_reason == "tool_use"

    await provider.aclose()
    assert client.closed
    assert provider._client is None


async def test_anthropic_provider_sends_temperature_only_when_configured() -> None:
    recorder = _Recorder(SimpleNamespace(content=[], usage=None, stop_reason="end_turn"))
    provider = AnthropicProvider(api_key="unused", model="older-model", temperature=0.2)
    provider._client = _FakeSdkClient(messages=recorder)
    await provider.complete(system="s", messages=[Message(role="user", content="q")])
    assert recorder.kwargs["temperature"] == 0.2


async def test_openai_provider_payload_and_parsing_with_stub_sdk() -> None:
    completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content="answer",
                    tool_calls=[
                        SimpleNamespace(
                            id="c1",
                            function=SimpleNamespace(name="sanctions_check", arguments="{bad"),
                        )
                    ],
                ),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3),
    )
    recorder = _Recorder(completion)
    client = _FakeSdkClient(chat=SimpleNamespace(completions=recorder))
    provider = OpenAIProvider(api_key="unused")
    provider._client = client

    resp = await provider.complete(
        system="sys",
        messages=[Message(role="tool", content="{}", name="hs_lookup", tool_call_id="c0")],
        tools=[ToolSpec(name="sanctions_check", description="d")],
    )

    sent = recorder.kwargs["messages"]
    assert sent[0] == {"role": "system", "content": "sys"}
    assert sent[1]["tool_call_id"] == "c0"
    assert sent[1]["name"] == "hs_lookup"
    assert recorder.kwargs["tools"][0]["function"]["name"] == "sanctions_check"
    assert resp.text == "answer"
    assert resp.tool_calls[0].arguments == {}
    assert resp.usage.total_tokens == 3

    await provider.aclose()
    assert client.closed
