"""Runtime agent implemented with a LangGraph state machine."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.base import AgentObservation, BaseAgent
from agents.config import AgentConfig
from planner.models import Task
from tools.base import BaseTool
from tools.registry import ToolRegistry


class RuntimeState(TypedDict):
    prompt: str
    task: Task
    observations: list[AgentObservation]
    thought: str
    action: tuple[str, dict[str, Any]] | None
    done: bool


class LangGraphRuntimeAgent(BaseAgent):
    """Think/Act/Observe/Reflect loop driven by LangGraph."""

    def __init__(
        self,
        config: AgentConfig,
        registry: ToolRegistry,
        blackboard_put: Any | None = None,
    ) -> None:
        super().__init__(config)
        self._registry = registry
        self._blackboard_put = blackboard_put
        self._graph = self._build_graph()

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

    def _build_graph(self):
        graph = StateGraph(RuntimeState)
        graph.add_node("think", self._think_node)
        graph.add_node("act", self._act_node)
        graph.add_node("observe", self._observe_node)
        graph.add_node("reflect", self._reflect_node)
        graph.add_edge(START, "think")
        graph.add_edge("think", "act")
        graph.add_edge("act", "observe")
        graph.add_edge("observe", "reflect")
        graph.add_conditional_edges(
            "reflect",
            lambda state: END if state["done"] else "think",
            {END: END, "think": "think"},
        )
        return graph.compile()

    async def run_task(self, task: Task) -> None:
        prompt = self._build_system_prompt(task)
        state: RuntimeState = {
            "prompt": prompt,
            "task": task,
            "observations": [],
            "thought": "",
            "action": None,
            "done": False,
        }
        result = await self._graph.ainvoke(state)
        observations = result["observations"]
        if not result["done"]:
            raise RuntimeError("LangGraphRuntimeAgent did not reach completion")
        uri = f"blackboard://{task.id}/trace.json"
        task.artifact_uri = uri
        if self._blackboard_put is not None:
            await self._blackboard_put(uri, {"observations": [o.model_dump() for o in observations]})

    async def _think_node(self, state: RuntimeState) -> dict[str, Any]:
        step = len(state["observations"])
        task = state["task"]
        if self._config.model_provider == "stub":
            thought = (
                f"[stub-think step={step}] plan next tool; "
                f"obs_count={len(state['observations'])} for task={task.title!r}"
            )
            return {"thought": thought}
        raise NotImplementedError("Wire an LLM provider here for LangGraphRuntimeAgent")

    async def _act_node(self, state: RuntimeState) -> dict[str, Any]:
        task = state["task"]
        tools = self._registry.resolve_many(task.required_tool_names)
        if not tools:
            return {"action": ("noop", {"thought": state["thought"]})}
        tool: BaseTool = tools[0]
        payload = {"thought": state["thought"], "task_id": str(task.id)}
        result = await tool.run_with_backoff(payload)
        return {"action": (tool.name, result)}

    async def _observe_node(self, state: RuntimeState) -> dict[str, Any]:
        if state["action"] is None:
            obs = AgentObservation(source="noop", content="no action", metadata={})
        else:
            name, result = state["action"]
            obs = AgentObservation(source=name, content=str(result), metadata=result)
        return {"observations": [*state["observations"], obs]}

    async def _reflect_node(self, state: RuntimeState) -> dict[str, Any]:
        if self._config.model_provider == "stub":
            done = len(state["observations"]) >= 1
            return {"done": done}
        raise NotImplementedError("Wire critic/LLM reflection for LangGraphRuntimeAgent")
