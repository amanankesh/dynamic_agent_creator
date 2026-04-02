"""Shared blackboard: Redis-backed with in-memory fallback for local dev."""

from __future__ import annotations

import json
from typing import Any

from memory.base import BaseMemory

try:
    import redis.asyncio as aioredis
except ImportError:
    aioredis = None  # type: ignore[misc, assignment]


class InMemoryBlackboard(BaseMemory):
    """Process-local blackboard (MVP / tests)."""

    def __init__(self) -> None:
        self._store: dict[str, list[tuple[str, dict[str, Any]]]] = {}

    async def put_json(self, uri: str, obj: Any) -> None:
        await self.append(uri, json.dumps(obj), metadata={"format": "json"})

    async def append(self, key: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        self._store.setdefault(key, []).append((content, metadata or {}))

    async def get_recent(self, key: str, limit: int) -> list[str]:
        rows = self._store.get(key, [])
        return [c for c, _ in rows[-limit:]]

    async def get_artifact_ref(self, key: str) -> str | None:
        recent = await self.get_recent(key, 1)
        return recent[-1] if recent else None


class RedisBlackboard(BaseMemory):
    """
    Shared blackboard pattern: store artifact bodies or pointers (S3 paths).
    Keys: e.g. blackboard://plan_id/task_id/summary.md
    """

    def __init__(self, redis_url: str) -> None:
        if aioredis is None:
            raise RuntimeError("redis asyncio client not available")
        self._url = redis_url
        self._client: Any = None

    async def connect(self) -> None:
        self._client = aioredis.from_url(self._url, decode_responses=True)

    async def append(self, key: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        if self._client is None:
            await self.connect()
        assert self._client is not None
        payload = json.dumps({"content": content, "metadata": metadata or {}})
        await self._client.rpush(key, payload)

    async def get_recent(self, key: str, limit: int) -> list[str]:
        if self._client is None:
            await self.connect()
        assert self._client is not None
        raw = await self._client.lrange(key, -limit, -1)
        out: list[str] = []
        for item in raw:
            try:
                out.append(json.loads(item)["content"])
            except (json.JSONDecodeError, KeyError):
                out.append(str(item))
        return out
