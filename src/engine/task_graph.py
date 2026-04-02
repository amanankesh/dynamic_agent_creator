"""Task graph engine: DAG validation, ready-set, critic rollback."""

from __future__ import annotations

from uuid import UUID

from planner.dag import assert_plan_is_dag, dependents_map, subgraph_reset_nodes
from planner.models import Plan, Task, TaskState

from engine.fsm import TaskFSM


class TaskGraphEngine:
    """
    Owns plan lifecycle: validates DAG at attach time, exposes ready tasks,
    applies critic rollback (failed node + dependents -> PENDING).
    """

    def __init__(self, plan: Plan) -> None:
        self._plan = plan
        self._graph = assert_plan_is_dag(plan)
        self._dependents = dependents_map(plan)
        self._task_map: dict[UUID, Task] = {t.id: t for t in plan.tasks}

    @property
    def plan(self) -> Plan:
        return self._plan

    def task(self, task_id: UUID) -> Task:
        t = self._task_map.get(task_id)
        if t is None:
            raise KeyError(task_id)
        return t

    def ready_tasks(self) -> list[Task]:
        """Tasks whose dependencies are all COMPLETED and self is PENDING."""
        ready: list[Task] = []
        for t in self._plan.tasks:
            if t.state != TaskState.PENDING:
                continue
            if all(self._task_map[d].state == TaskState.COMPLETED for d in t.dependencies):
                ready.append(t)
        return ready

    def rollback_subgraph(self, failed_task_id: UUID) -> frozenset[UUID]:
        """
        Critic authority: reset failed node and all dependents to PENDING (READY semantics
        folded into PENDING until deps satisfied).
        """
        reset_ids = subgraph_reset_nodes(self._plan, failed_task_id)
        for tid in reset_ids:
            TaskFSM.reset_to_pending(self._task_map[tid])
        return reset_ids

    def incomplete_dependents(self, task_id: UUID) -> list[UUID]:
        """Dependencies not yet COMPLETED."""
        t = self.task(task_id)
        return [d for d in t.dependencies if self._task_map[d].state != TaskState.COMPLETED]
