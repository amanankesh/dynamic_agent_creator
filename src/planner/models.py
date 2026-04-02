"""Core domain models: Goal, Task, Plan (DAG metadata)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, FrozenSet
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator


class TaskState(str, Enum):
    """FSM states for a task node in the DAG."""

    PENDING = "PENDING"  # waiting on dependencies or freshly reset
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class Task(BaseModel):
    """A single unit of work in the plan graph."""

    model_config = {"frozen": False}

    id: UUID = Field(default_factory=uuid4)
    title: str = Field(..., min_length=1, description="Short human-readable title")
    description: str = Field(default="", description="Detailed instructions for the agent")
    dependencies: FrozenSet[UUID] = Field(default_factory=frozenset)
    required_tool_names: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Tool names to inject into the agent prompt for this task",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
    state: TaskState = TaskState.PENDING
    artifact_uri: str | None = Field(
        default=None,
        description="Blackboard URI for primary output artifact (e.g. blackboard://task_id/summary.md)",
    )

    @field_validator("dependencies", mode="before")
    @classmethod
    def _coerce_deps(cls, v: Any) -> FrozenSet[UUID]:
        if v is None:
            return frozenset()
        if isinstance(v, frozenset):
            return v
        return frozenset(v)


class Goal(BaseModel):
    """User-stated objective to be decomposed into a Plan."""

    text: str = Field(..., min_length=1)
    context: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    """A validated DAG of tasks derived from a Goal."""

    goal: Goal
    tasks: tuple[Task, ...] = Field(..., min_length=1)
    root_task_ids: FrozenSet[UUID] = Field(
        default_factory=frozenset,
        description="Optional explicit roots; if empty, roots are inferred (no incoming edges)",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    plan_id: UUID = Field(default_factory=uuid4)

    def task_by_id(self, task_id: UUID) -> Task | None:
        for t in self.tasks:
            if t.id == task_id:
                return t
        return None

    def dependency_count(self) -> int:
        """Total number of dependency edges (u depends on v => one edge v->u in topological sense)."""
        return sum(len(t.dependencies) for t in self.tasks)
