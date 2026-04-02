"""Runtime agent: Think -> Act -> Observe -> Reflect loop."""

from __future__ import annotations

from typing import Any

from agents.base import AgentObservation, BaseAgent
from agents.config import AgentConfig
from memory.context_pruner import ContextPruner
from planner.models import Task
from tools.base import BaseTool
from tools.registry import ToolRegistry


class RuntimeAgent(BaseAgent):
    """
    Dynamic agent whose prompt is assembled from task + injected tool schemas.
    Brain loop (stub LLM): Think -> Act -> Observe -> Reflect until stop or max iterations.
    """

    def __init__(
        self,
        config: AgentConfig,
        registry: ToolRegistry,
        blackboard_put: Any | None = None,
        context_pruner: ContextPruner | None = None,
    ) -> None:
        super().__init__(config)
        self._registry = registry
        self._blackboard_put = blackboard_put
        self._context_pruner = context_pruner

    def _build_system_prompt(self, task: Task) -> str:
        tools = self._registry.resolve_many(task.required_tool_names)
        lines = [
            "You are a specialist agent executing one DAG task.",
            f"Task: {task.title}",
            f"Description: {task.description}",
            "Available tools (inject into reasoning):",
        ]
        for t in tools:
            lines.append(f"- {t.name}: {t.description}")
        return "\n".join(lines)

    async def run_task(self, task: Task) -> None:
        observations: list[AgentObservation] = []
        prompt = self._build_system_prompt(task)
        for i in range(self._config.max_loop_iterations):
            obs_for_think = (
                await self._context_pruner.prune(observations)
                if self._context_pruner is not None
                else observations
            )
            thought = await self._think(prompt, task, obs_for_think, step=i)
            action = await self._act(task, thought)
            obs = await self._observe(action)
            observations.append(obs)
            done = await self._reflect(task, observations)
            if done:
                uri = f"blackboard://{task.id}/trace.json"
                task.artifact_uri = uri
                if self._blackboard_put is not None:
                    await self._blackboard_put(uri, {"observations": [o.model_dump() for o in observations]})
                return
        raise RuntimeError("RuntimeAgent exceeded max_loop_iterations without completion")

    async def _think(
        self,
        prompt: str,
        task: Task,
        observations: list[AgentObservation],
        step: int,
    ) -> str:
        if self._config.model_provider == "stub":
            return (
                f"[stub-think step={step}] plan next tool; "
                f"obs_count={len(observations)} for task={task.title!r}"
            )
        raise NotImplementedError("Wire LLM with structured JSON mode here")

    async def _act(self, task: Task, thought: str) -> tuple[str, dict[str, Any]]:
        tools = self._registry.resolve_many(task.required_tool_names)
        if not tools:
            return "noop", {"thought": thought}
        tool: BaseTool = tools[0]
        payload = {"thought": thought, "task_id": str(task.id)}
        result = await tool.run_with_backoff(payload)
        return tool.name, result

    async def _observe(self, action: tuple[str, dict[str, Any]]) -> AgentObservation:
        name, result = action
        return AgentObservation(source=name, content=str(result), metadata=result)

    async def _reflect(self, task: Task, observations: list[AgentObservation]) -> bool:
        if self._config.model_provider == "stub":
            return len(observations) >= 1
        raise NotImplementedError("Wire critic/LLM reflection")
