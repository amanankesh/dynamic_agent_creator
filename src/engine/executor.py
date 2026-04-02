"""Executor hooks: wire RuntimeAgent / tools with backoff."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from planner.models import Task, TaskState

from engine.fsm import TaskFSM

if TYPE_CHECKING:
    from agents.runtime import RuntimeAgent


ExecuteFn = Callable[[Task], Awaitable[None]]


async def execute_task_with_agent(
    task: Task,
    agent: "RuntimeAgent",
    *,
    max_attempts: int = 5,
    base_delay_s: float = 0.5,
    max_delay_s: float = 30.0,
) -> None:
    """FSM + agent loop with exponential backoff between attempts."""
    for attempt in range(max_attempts):
        try:
            if task.state != TaskState.PENDING:
                TaskFSM.reset_to_pending(task)
            TaskFSM.start(task)
            await agent.run_task(task)
            TaskFSM.complete(task)
            return
        except Exception:
            if task.state == TaskState.RUNNING:
                TaskFSM.fail(task)
            if attempt < max_attempts - 1:
                TaskFSM.reset_to_pending(task)
                delay = min(base_delay_s * (2**attempt), max_delay_s)
                delay *= 0.5 + random.random() * 0.5
                await asyncio.sleep(delay)
            else:
                raise
