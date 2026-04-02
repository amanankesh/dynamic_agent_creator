"""Goal parsing and decomposition into a structured Plan (DAG)."""

from __future__ import annotations

import re
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel

from planner.dag import assert_plan_is_dag
from planner.models import Goal, Plan, Task, TaskState


class PlannerConfig(BaseModel):
    """Planner behavior flags."""

    min_tasks_for_domain_decomposition: int = 4


def _normalize_goal_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _build_lip_sync_dag() -> tuple[Task, ...]:
    """
    Decompose 'Build a lip-sync model' into a valid DAG with >= 4 dependency edges.

    Graph (dep -> consumer): research -> dataset, research -> architecture;
    dataset -> training; architecture -> training; training -> evaluation.
    """
    research = Task(
        title="Research lip-sync and AV synchronization",
        description=(
            "Survey literature on lip-sync, Wav2Lip-style models, metrics (LSE-D, sync confidence), "
            "and dataset requirements. Write blackboard artifact research_summary.md."
        ),
        required_tool_names=("web_search", "document_write"),
        metadata={"phase": "research"},
    )
    dataset = Task(
        title="Prepare aligned audio-visual dataset",
        description=(
            "Define preprocessing, face cropping, and frame-audio alignment pipeline. "
            "Document data schema and storage layout on the blackboard."
        ),
        dependencies=frozenset({research.id}),
        required_tool_names=("code_exec", "document_write"),
        metadata={"phase": "data"},
    )
    architecture = Task(
        title="Design model architecture",
        description=(
            "Specify encoder-decoder or diffusion-based lip-sync architecture, loss functions, "
            "and training schedule. Store design spec as blackboard artifact."
        ),
        dependencies=frozenset({research.id}),
        required_tool_names=("document_write",),
        metadata={"phase": "design"},
    )
    training = Task(
        title="Train lip-sync model",
        description=(
            "Implement training loop, checkpoints, and logging. Reference dataset and architecture artifacts."
        ),
        dependencies=frozenset({dataset.id, architecture.id}),
        required_tool_names=("code_exec", "document_write"),
        metadata={"phase": "train"},
    )
    evaluation = Task(
        title="Evaluate and report",
        description=(
            "Run quantitative metrics and qualitative demos; publish evaluation_report.md to blackboard."
        ),
        dependencies=frozenset({training.id}),
        required_tool_names=("code_exec", "document_write"),
        metadata={"phase": "eval"},
    )
    return (research, dataset, architecture, training, evaluation)


def _generic_linear_plan(goal: Goal, n: int = 4) -> tuple[Task, ...]:
    """Fallback: linear chain of n tasks (n-1 dependency edges)."""
    tasks: list[Task] = []
    prev_id: UUID | None = None
    for i in range(n):
        deps = frozenset({prev_id}) if prev_id is not None else frozenset()
        t = Task(
            title=f"Step {i + 1}: advance goal",
            description=f"Work toward: {goal.text} (sub-step {i + 1})",
            dependencies=deps,
            required_tool_names=("document_write",),
            metadata={"step_index": i},
        )
        tasks.append(t)
        prev_id = t.id
    return tuple(tasks)


class GoalParser:
    """
    Parses a natural-language goal into a Plan.

    MVP: template decomposition for known domains + safe generic fallback.
    Replace `decompose` with an LLM structured call in production.
    """

    def __init__(self, config: PlannerConfig | None = None) -> None:
        self._config = config or PlannerConfig()

    def parse(self, goal_text: str, context: dict | None = None) -> Plan:
        goal = Goal(text=goal_text, context=context or {})
        tasks = self.decompose(goal)
        plan = Plan(goal=goal, tasks=tasks)
        assert_plan_is_dag(plan)
        return plan

    def decompose(self, goal: Goal) -> tuple[Task, ...]:
        key = _normalize_goal_text(goal.text)
        if "lip-sync" in key or "lip sync" in key or "lipsync" in key:
            tasks = _build_lip_sync_dag()
        else:
            tasks = _generic_linear_plan(goal, max(self._config.min_tasks_for_domain_decomposition, 4))
        for t in tasks:
            t.state = TaskState.PENDING
        return tasks


class PlannerProtocol(Protocol):
    """Interface for pluggable planners (LLM-backed, rule-based, hybrid)."""

    def parse(self, goal_text: str, context: dict | None = None) -> Plan:
        ...
