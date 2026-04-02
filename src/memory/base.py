"""Abstract memory interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseMemory(ABC):
    """Unified memory contract (short-term, blackboard, or vector)."""

    @abstractmethod
    async def append(self, key: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        ...

    @abstractmethod
    async def get_recent(self, key: str, limit: int) -> list[str]:
        ...


class BaseVectorMemory(ABC):
    @abstractmethod
    async def upsert(self, doc_id: str, text: str, metadata: dict[str, Any] | None = None) -> None:
        ...

    @abstractmethod
    async def query(self, text: str, k: int = 5) -> list[tuple[str, float, dict[str, Any]]]:
        ...
