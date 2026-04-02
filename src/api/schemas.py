"""HTTP request/response models."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel

from planner.models import Plan, TaskState


class PlanResponse(BaseModel):
    plan_id: UUID
    goal_text: str
    task_count: int
    dependency_edges: int
    is_dag: bool = True
    tasks: list[dict[str, Any]]


class TaskView(BaseModel):
    id: UUID
    title: str
    state: TaskState
    dependencies: list[UUID]


def plan_to_response(plan: Plan) -> PlanResponse:
    return PlanResponse(
        plan_id=plan.plan_id,
        goal_text=plan.goal.text,
        task_count=len(plan.tasks),
        dependency_edges=plan.dependency_count(),
        tasks=[
            {
                "id": str(t.id),
                "title": t.title,
                "state": t.state.value,
                "dependencies": [str(d) for d in t.dependencies],
                "tools": list(t.required_tool_names),
            }
            for t in plan.tasks
        ],
    )
