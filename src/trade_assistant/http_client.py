"""Shared async HTTP client with timeouts and retry/backoff.

One ``httpx.AsyncClient`` is created per process (FastAPI lifespan or CLI
``async with`` block) and shared by every component that talks HTTP, so
connection pools are reused and closed exactly once.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any, Self

import httpx

logger = logging.getLogger(__name__)

SleepFn = Callable[[float], Awaitable[None]]

RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class UpstreamError(Exception):
    """An upstream HTTP dependency failed after retries (or non-retryably)."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class HttpTimeouts:
    connect: float = 5.0
    read: float = 60.0
    write: float = 30.0
    pool: float = 5.0

    def to_httpx(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.connect, read=self.read, write=self.write, pool=self.pool
        )


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with jitter, honouring ``Retry-After``.

    ``max_attempts`` counts the first try, so 4 means 1 try + 3 retries.
    """

    max_attempts: int = 4
    backoff_base: float = 0.5
    backoff_max: float = 8.0
    jitter: float = 0.1
    retry_statuses: frozenset[int] = field(default=RETRYABLE_STATUSES)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

    def backoff(self, attempt: int, rng: random.Random) -> float:
        """Delay before retry number ``attempt`` (1-based)."""
        base = min(self.backoff_max, self.backoff_base * float(2 ** (attempt - 1)))
        spread = base * self.jitter
        return max(0.0, base + rng.uniform(-spread, spread))


def parse_retry_after(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header (delta-seconds or HTTP date)."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
        return max(0.0, (when - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError):
        return None


def build_async_client(
    timeouts: HttpTimeouts | None = None,
    max_connections: int = 50,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create the process-wide ``httpx.AsyncClient``.

    ``transport`` exists for tests (``httpx.MockTransport``).
    """
    return httpx.AsyncClient(
        timeout=(timeouts or HttpTimeouts()).to_httpx(),
        limits=httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_connections // 2 or 1,
        ),
        transport=transport,
        headers={"user-agent": "trade-llm-assistant"},
    )


class RetryingClient:
    """Thin wrapper over a shared ``httpx.AsyncClient`` adding retries.

    Retries on transport errors (connect/read timeouts, resets) and on
    statuses in ``RetryPolicy.retry_statuses``. Other 4xx fail fast.
    Does not own the underlying client unless ``owns_client`` is true.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        retry: RetryPolicy | None = None,
        *,
        owns_client: bool = False,
        sleep: SleepFn = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.client = client
        self.retry = retry or RetryPolicy()
        self._owns_client = owns_client
        self._sleep = sleep
        self._rng = rng or random.Random()

    async def request(
        self,
        method: str,
        url: str,
        *,
        json: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        last_error: str = "no attempts made"
        last_status: int | None = None
        for attempt in range(1, self.retry.max_attempts + 1):
            retry_after: float | None = None
            try:
                response = await self.client.request(method, url, json=json, headers=headers)
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                last_status = None
            else:
                if response.status_code < 400:
                    return response
                last_status = response.status_code
                last_error = f"HTTP {response.status_code} from {method} {url}"
                if response.status_code not in self.retry.retry_statuses:
                    raise UpstreamError(last_error, status_code=response.status_code)
                retry_after = parse_retry_after(response.headers.get("retry-after"))

            if attempt == self.retry.max_attempts:
                break
            delay = self.retry.backoff(attempt, self._rng)
            if retry_after is not None:
                delay = min(self.retry.backoff_max, max(delay, retry_after))
            logger.warning(
                "retrying %s %s (attempt %d/%d) in %.2fs: %s",
                method,
                url,
                attempt + 1,
                self.retry.max_attempts,
                delay,
                last_error,
            )
            await self._sleep(delay)

        raise UpstreamError(
            f"{last_error} (gave up after {self.retry.max_attempts} attempts)",
            status_code=last_status,
        )

    async def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        response = await self.request("POST", url, json=payload, headers=headers)
        try:
            return response.json()
        except ValueError as exc:
            raise UpstreamError(f"Invalid JSON from {url}: {exc}") from exc

    async def aclose(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()
