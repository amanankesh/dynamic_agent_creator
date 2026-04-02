"""Exponential backoff for LLM and tool calls."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


async def async_retry_with_backoff(
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 5,
    base_delay_s: float = 0.5,
    max_delay_s: float = 30.0,
    jitter: bool = True,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return await fn()
        except retry_on as exc:
            last_exc = exc
            if attempt == max_attempts - 1:
                raise
            delay = min(base_delay_s * (2**attempt), max_delay_s)
            if jitter:
                delay *= 0.5 + random.random() * 0.5
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc


def sync_retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_attempts: int = 5,
    base_delay_s: float = 0.5,
    max_delay_s: float = 30.0,
    jitter: bool = True,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    import time

    last_exc: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except retry_on as exc:
            last_exc = exc
            if attempt == max_attempts - 1:
                raise
            delay = min(base_delay_s * (2**attempt), max_delay_s)
            if jitter:
                delay *= 0.5 + random.random() * 0.5
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc
