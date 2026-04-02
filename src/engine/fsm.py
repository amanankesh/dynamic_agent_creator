"""Task state machine transitions."""

from __future__ import annotations

from planner.models import Task, TaskState


class TaskFSM:
    """Valid transitions: PENDING <-> (RUNNING) -> COMPLETED | FAILED; rollback -> PENDING."""

    @staticmethod
    def start(task: Task) -> None:
        if task.state != TaskState.PENDING:
            raise ValueError(f"Cannot start task in state {task.state}")
        task.state = TaskState.RUNNING

    @staticmethod
    def complete(task: Task) -> None:
        if task.state != TaskState.RUNNING:
            raise ValueError(f"Cannot complete task in state {task.state}")
        task.state = TaskState.COMPLETED

    @staticmethod
    def fail(task: Task) -> None:
        if task.state != TaskState.RUNNING:
            raise ValueError(f"Cannot fail task in state {task.state}")
        task.state = TaskState.FAILED

    @staticmethod
    def reset_to_pending(task: Task) -> None:
        """Used for critic rollback and executor retries."""
        if task.state not in (
            TaskState.PENDING,
            TaskState.RUNNING,
            TaskState.FAILED,
            TaskState.COMPLETED,
        ):
            raise ValueError(f"Cannot reset task from state {task.state}")
        task.state = TaskState.PENDING
