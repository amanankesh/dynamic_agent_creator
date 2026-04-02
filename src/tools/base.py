"""Abstract tool base with resilient execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from engine.retry import async_retry_with_backoff


class ToolSchema(BaseModel):
    """Structured tool metadata for prompt injection."""

    model_config = {"frozen": True}

    name: str
    description: str
    parameters_json_schema: dict[str, Any] = Field(default_factory=dict)


class BaseTool(ABC):
    """All tools implement name, description, and async execution."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        ...

    @abstractmethod
    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        ...

    def schema(self) -> ToolSchema:
        return ToolSchema(name=self.name, description=self.description)

    async def run_with_backoff(
        self,
        arguments: dict[str, Any],
        *,
        max_attempts: int = 5,
    ) -> dict[str, Any]:
        async def _call() -> dict[str, Any]:
            return await self.execute(arguments)

        return await async_retry_with_backoff(_call, max_attempts=max_attempts)
