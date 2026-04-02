"""Critic agent: evaluation + authority to roll back DAG state."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from agents.base import BaseAgent
from agents.config import AgentConfig
from engine.task_graph import TaskGraphEngine
from eval.scoring import TaskScore, stub_score_task_output
from planner.models import Task


class CriticVerdict(BaseModel):
    model_config = {"frozen": True}

    task_id: UUID
    passed: bool
    score: TaskScore
    rollback_nodes: frozenset[UUID] = Field(default_factory=frozenset)


class CriticAgent(BaseAgent):
    """
    Evaluates a completed task; on failure, resets the task and its dependents via
    TaskGraphEngine.rollback_subgraph (blackboard pattern: fix upstream artifacts).
    """

    def __init__(self, config: AgentConfig, engine: TaskGraphEngine) -> None:
        super().__init__(config)
        self._engine = engine

    async def run_task(self, task: Task) -> None:
        raise NotImplementedError("Use evaluate_and_maybe_rollback for the critic")

    async def evaluate_and_maybe_rollback(
        self,
        task: Task,
        payload: dict[str, Any] | None = None,
    ) -> CriticVerdict:
        data = payload or {
            "artifact_uri": task.artifact_uri,
        }
        score = stub_score_task_output(data)
        if score.passed:
            return CriticVerdict(task_id=task.id, passed=True, score=score)

        reset = self._engine.rollback_subgraph(task.id)
        return CriticVerdict(
            task_id=task.id,
            passed=False,
            score=score,
            rollback_nodes=reset,
        )
