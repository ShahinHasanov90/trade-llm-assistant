"""gather_bounded: ordering, concurrency cap, TaskGroup error propagation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from trade_assistant.concurrency import gather_bounded, leaf_exceptions


class Tracker:
    def __init__(self) -> None:
        self.in_flight = 0
        self.peak = 0
        self.started: list[int] = []

    def job(self, i: int, delay: float = 0.01) -> Callable[[], Awaitable[int]]:
        async def run() -> int:
            self.started.append(i)
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            try:
                await asyncio.sleep(delay)
            finally:
                self.in_flight -= 1
            return i * 10

        return run


async def test_results_preserve_input_order() -> None:
    tracker = Tracker()
    # Later jobs finish first; output order must still follow input order.
    jobs = [tracker.job(i, delay=0.05 - i * 0.01) for i in range(5)]
    assert await gather_bounded(jobs, limit=5) == [0, 10, 20, 30, 40]


@pytest.mark.parametrize("limit", [1, 2, 3])
async def test_semaphore_caps_concurrency(limit: int) -> None:
    tracker = Tracker()
    await gather_bounded([tracker.job(i) for i in range(10)], limit=limit)
    assert tracker.peak == limit


async def test_runs_concurrently_when_allowed() -> None:
    tracker = Tracker()
    await gather_bounded([tracker.job(i) for i in range(6)], limit=10)
    assert tracker.peak == 6


async def test_first_failure_cancels_siblings_and_raises_group() -> None:
    cancelled: list[int] = []

    def slow(i: int) -> Callable[[], Awaitable[int]]:
        async def run() -> int:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.append(i)
                raise
            return i

        return run

    async def boom() -> int:
        await asyncio.sleep(0.01)
        raise RuntimeError("upstream exploded")

    with pytest.raises(ExceptionGroup) as info:
        await asyncio.wait_for(gather_bounded([slow(0), boom, slow(2)], limit=3), timeout=5)

    assert info.group_contains(RuntimeError, match="upstream exploded")
    assert sorted(cancelled) == [0, 2]


async def test_queued_jobs_are_cancelled_after_failure() -> None:
    tracker = Tracker()
    finished: list[int] = []

    def job(i: int) -> Callable[[], Awaitable[int]]:
        inner = tracker.job(i, delay=0.05)

        async def run() -> int:
            value = await inner()
            finished.append(i)
            return value

        return run

    async def boom() -> int:
        raise ValueError("bad input")

    jobs: list[Callable[[], Awaitable[int]]] = [boom, *(job(i) for i in range(5))]
    with pytest.raises(ExceptionGroup):
        await gather_bounded(jobs, limit=1)
    # A waiter woken by the released slot may start before the cancellation
    # lands, but no more than ``limit`` jobs start and none completes.
    assert len(tracker.started) <= 1
    assert finished == []
    assert tracker.in_flight == 0


async def test_multiple_failures_are_all_reported() -> None:
    async def fail(msg: str) -> int:
        raise KeyError(msg)

    with pytest.raises(ExceptionGroup) as info:
        await gather_bounded([lambda: fail("a"), lambda: fail("b")], limit=2)
    assert {str(e) for e in leaf_exceptions(info.value)} == {"'a'", "'b'"}


async def test_empty_input_and_invalid_limit() -> None:
    assert await gather_bounded([], limit=3) == []
    with pytest.raises(ValueError, match="limit"):
        await gather_bounded([Tracker().job(0)], limit=0)


def test_leaf_exceptions_flattens_nested_groups() -> None:
    a, b, c = ValueError("a"), TypeError("b"), KeyError("c")
    nested = ExceptionGroup("outer", [a, ExceptionGroup("inner", [b, c])])
    assert leaf_exceptions(nested) == [a, b, c]
    assert leaf_exceptions(a) == [a]
