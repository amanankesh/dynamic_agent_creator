"""Abstract base agent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from agents.config import AgentConfig
from planner.models import Task


class AgentObservation(BaseModel):
    """Single observation from the environment or a tool."""

    model_config = {"frozen": True}

    source: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseAgent(ABC):
    """Interface for all agents (specialists, orchestrators, critics)."""

    def __init__(self, config: AgentConfig) -> None:
        self._config = config

    @property
    def config(self) -> AgentConfig:
        return self._config

    @abstractmethod
    async def run_task(self, task: Task) -> None:
        """Execute one DAG task to completion (may use internal Think-Act-Observe-Reflect)."""
        ...
