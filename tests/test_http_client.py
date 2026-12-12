"""RetryingClient: retries, backoff and Retry-After, using httpx.MockTransport."""

from __future__ import annotations

import random
from collections.abc import Callable

import httpx
import pytest

from tests.conftest import RecordingSleep
from trade_assistant.http_client import (
    HttpTimeouts,
    RetryingClient,
    RetryPolicy,
    UpstreamError,
    build_async_client,
    parse_retry_after,
)

URL = "https://upstream.test/v1/thing"


def scripted(responses: list[httpx.Response | Exception]) -> tuple[httpx.MockTransport, list[int]]:
    """Transport replaying ``responses`` in order; returns (transport, call counter)."""
    calls = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        item = responses[min(calls[0], len(responses) - 1)]
        calls[0] += 1
        if isinstance(item, Exception):
            raise item
        return item

    return httpx.MockTransport(handler), calls


def make_client(
    transport: httpx.MockTransport,
    sleep: RecordingSleep,
    policy: RetryPolicy | None = None,
) -> RetryingClient:
    raw = build_async_client(transport=transport)
    return RetryingClient(
        raw,
        policy or RetryPolicy(max_attempts=4, backoff_base=0.5, backoff_max=8.0, jitter=0.0),
        owns_client=True,
        sleep=sleep,
        rng=random.Random(0),
    )


async def test_retries_429_then_succeeds(recording_sleep: RecordingSleep) -> None:
    transport, calls = scripted(
        [httpx.Response(429), httpx.Response(429), httpx.Response(200, json={"ok": True})]
    )
    async with make_client(transport, recording_sleep) as client:
        data = await client.post_json(URL, {"x": 1})
    assert data == {"ok": True}
    assert calls[0] == 3
    # Exponential: base 0.5 then 1.0 (jitter disabled).
    assert recording_sleep.delays == [0.5, 1.0]


@pytest.mark.parametrize("status", [500, 502, 503, 504])
async def test_retries_5xx_until_exhausted(recording_sleep: RecordingSleep, status: int) -> None:
    transport, calls = scripted([httpx.Response(status)])
    async with make_client(transport, recording_sleep) as client:
        with pytest.raises(UpstreamError) as info:
            await client.post_json(URL, {})
    assert calls[0] == 4
    assert info.value.status_code == status
    assert "gave up after 4 attempts" in str(info.value)
    assert recording_sleep.delays == [0.5, 1.0, 2.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_client_errors_fail_fast(recording_sleep: RecordingSleep, status: int) -> None:
    transport, calls = scripted([httpx.Response(status)])
    async with make_client(transport, recording_sleep) as client:
        with pytest.raises(UpstreamError) as info:
            await client.post_json(URL, {})
    assert calls[0] == 1
    assert info.value.status_code == status
    assert recording_sleep.delays == []


async def test_retry_after_header_is_honoured(recording_sleep: RecordingSleep) -> None:
    transport, _ = scripted(
        [httpx.Response(429, headers={"retry-after": "3"}), httpx.Response(200, json=[])]
    )
    async with make_client(transport, recording_sleep) as client:
        await client.post_json(URL, {})
    assert recording_sleep.delays == [3.0]


async def test_retry_after_is_capped_by_backoff_max(recording_sleep: RecordingSleep) -> None:
    transport, _ = scripted(
        [httpx.Response(503, headers={"retry-after": "120"}), httpx.Response(200, json={})]
    )
    async with make_client(transport, recording_sleep) as client:
        await client.post_json(URL, {})
    assert recording_sleep.delays == [8.0]


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: httpx.ConnectError("refused"),
        lambda: httpx.ReadTimeout("slow"),
        lambda: httpx.RemoteProtocolError("reset"),
    ],
)
async def test_transport_errors_are_retried(
    recording_sleep: RecordingSleep, error_factory: Callable[[], Exception]
) -> None:
    transport, calls = scripted([error_factory(), httpx.Response(200, json={"ok": 1})])
    async with make_client(transport, recording_sleep) as client:
        assert await client.post_json(URL, {}) == {"ok": 1}
    assert calls[0] == 2


async def test_transport_error_exhaustion_raises_upstream(recording_sleep: RecordingSleep) -> None:
    transport, calls = scripted([httpx.ConnectError("down")])
    policy = RetryPolicy(max_attempts=2, jitter=0.0)
    async with make_client(transport, recording_sleep, policy) as client:
        with pytest.raises(UpstreamError) as info:
            await client.post_json(URL, {})
    assert calls[0] == 2
    assert info.value.status_code is None
    assert "ConnectError" in str(info.value)


async def test_invalid_json_body_raises_upstream(recording_sleep: RecordingSleep) -> None:
    transport, _ = scripted([httpx.Response(200, content=b"not json")])
    async with make_client(transport, recording_sleep) as client:
        with pytest.raises(UpstreamError, match="Invalid JSON"):
            await client.post_json(URL, {})


async def test_non_owning_client_leaves_shared_pool_open(recording_sleep: RecordingSleep) -> None:
    transport, _ = scripted([httpx.Response(200, json={})])
    raw = build_async_client(transport=transport)
    async with RetryingClient(raw, sleep=recording_sleep):
        pass
    assert not raw.is_closed
    await raw.aclose()


def test_backoff_grows_exponentially_and_is_capped() -> None:
    policy = RetryPolicy(backoff_base=1.0, backoff_max=5.0, jitter=0.0)
    rng = random.Random(0)
    assert [policy.backoff(n, rng) for n in range(1, 6)] == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_backoff_jitter_stays_within_bounds() -> None:
    policy = RetryPolicy(backoff_base=1.0, backoff_max=10.0, jitter=0.2)
    rng = random.Random(42)
    for _ in range(200):
        assert 0.8 <= policy.backoff(1, rng) <= 1.2


def test_retry_policy_validates_attempts() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        RetryPolicy(max_attempts=0)


@pytest.mark.parametrize(
    ("header", "expected"),
    [(None, None), ("", None), ("2", 2.0), ("1.5", 1.5), ("-4", 0.0), ("soon", None)],
)
def test_parse_retry_after_seconds(header: str | None, expected: float | None) -> None:
    assert parse_retry_after(header) == expected


def test_parse_retry_after_http_date_in_past_is_zero() -> None:
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0.0


def test_timeouts_map_to_httpx() -> None:
    t = HttpTimeouts(connect=1.0, read=2.0, write=3.0, pool=4.0).to_httpx()
    assert (t.connect, t.read, t.write, t.pool) == (1.0, 2.0, 3.0, 4.0)
