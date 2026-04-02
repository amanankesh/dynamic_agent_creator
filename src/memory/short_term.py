"""Short-term conversation / task context."""

from __future__ import annotations

from typing import Any

from memory.base import BaseMemory


class ShortTermMemory(BaseMemory):
    """Ring buffer per session key."""

    def __init__(self, max_items: int = 64) -> None:
        self._max = max_items
        self._buf: dict[str, list[str]] = {}

    async def append(self, key: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        buf = self._buf.setdefault(key, [])
        buf.append(content)
        if len(buf) > self._max:
            del buf[: len(buf) - self._max]

    async def get_recent(self, key: str, limit: int) -> list[str]:
        buf = self._buf.get(key, [])
        return buf[-limit:]
