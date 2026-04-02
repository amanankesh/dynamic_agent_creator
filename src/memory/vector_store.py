"""Long-term vector memory (Chroma/FAISS placeholder)."""

from __future__ import annotations

from typing import Any

from memory.base import BaseVectorMemory


class InMemoryVectorMemory(BaseVectorMemory):
    """Trivial keyword overlap scorer for MVP; swap for chromadb or faiss."""

    def __init__(self) -> None:
        self._docs: dict[str, tuple[str, dict[str, Any]]] = {}

    async def upsert(self, doc_id: str, text: str, metadata: dict[str, Any] | None = None) -> None:
        self._docs[doc_id] = (text, metadata or {})

    async def query(self, text: str, k: int = 5) -> list[tuple[str, float, dict[str, Any]]]:
        words = set(text.lower().split())
        scored: list[tuple[str, float, dict[str, Any]]] = []
        for doc_id, (body, meta) in self._docs.items():
            bw = set(body.lower().split())
            overlap = len(words & bw)
            scored.append((doc_id, float(overlap), meta))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
