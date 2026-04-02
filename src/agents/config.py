"""Agent configuration (Pydantic)."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    """Static configuration for a runtime agent instance."""

    model_config = {"frozen": True}

    agent_id: UUID = Field(default_factory=uuid4)
    name: str = Field(..., min_length=1)
    model_provider: Literal["openai", "anthropic", "google", "stub"] = "stub"
    model_name: str = "stub"
    max_loop_iterations: int = Field(default=8, ge=1, le=64)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    extra: dict[str, Any] = Field(default_factory=dict)
