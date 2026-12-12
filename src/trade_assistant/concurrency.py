"""Structured, bounded concurrency helpers built on ``asyncio.TaskGroup``."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar, cast

T = TypeVar("T")


async def gather_bounded(
    factories: Sequence[Callable[[], Awaitable[T]]],
    limit: int,
) -> list[T]:
    """Run ``factories`` concurrently, at most ``limit`` at a time.

    Results keep the input order. Factories (not coroutines) are taken so
    nothing is created before a semaphore slot is free. Error semantics are
    those of ``asyncio.TaskGroup``: the first failure cancels the remaining
    tasks and the failures are raised together as an ``ExceptionGroup``.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if not factories:
        return []

    semaphore = asyncio.Semaphore(limit)
    results: list[T | None] = [None] * len(factories)

    async def run(index: int, factory: Callable[[], Awaitable[T]]) -> None:
        async with semaphore:
            results[index] = await factory()

    async with asyncio.TaskGroup() as tg:
        for i, factory in enumerate(factories):
            tg.create_task(run(i, factory))

    # Every slot was filled: TaskGroup only exits normally if all tasks did.
    return cast("list[T]", results)


def leaf_exceptions(exc: BaseException) -> list[BaseException]:
    """Flatten (possibly nested) exception groups into their leaf errors."""
    if isinstance(exc, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for inner in exc.exceptions:
            leaves.extend(leaf_exceptions(inner))
        return leaves
    return [exc]
