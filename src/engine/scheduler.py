"""Async scheduling: parallel-ready tasks from the DAG."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from planner.models import Plan, Task

from engine.task_graph import TaskGraphEngine


TaskRunner = Callable[[Task], Awaitable[None]]


class DAGScheduler:
    """
    Drains the DAG: while work remains, schedules all currently ready tasks concurrently.
    """

    def __init__(self, engine: TaskGraphEngine, runner: TaskRunner) -> None:
        self._engine = engine
        self._runner = runner

    async def run_to_completion(self) -> None:
        while True:
            ready = self._engine.ready_tasks()
            if not ready:
                if self._all_terminal():
                    return
                await asyncio.sleep(0)
                continue
            await asyncio.gather(*(self._runner(t) for t in ready))

    def _all_terminal(self) -> bool:
        from planner.models import TaskState

        for t in self._engine.plan.tasks:
            if t.state not in (TaskState.COMPLETED, TaskState.FAILED):
                return False
        return True


def schedule_plan(plan: Plan, runner: TaskRunner) -> asyncio.Task[None]:
    """Fire-and-forget schedule helper."""
    engine = TaskGraphEngine(plan)
    sched = DAGScheduler(engine, runner)
    return asyncio.create_task(sched.run_to_completion())
