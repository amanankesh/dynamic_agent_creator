"""Dynamic agent instantiation and prompt assembly hooks."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from agents.config import AgentConfig
from agents.langgraph_runtime import LangGraphRuntimeAgent
from agents.runtime import RuntimeAgent
from memory.blackboard import InMemoryBlackboard
from tools.base import BaseTool
from tools.registry import ToolRegistry


BlackboardPut = Callable[[str, Any], Awaitable[None]]


class AgentFactory:
    """Builds RuntimeAgent instances with task-specific tool injection via the registry."""

    def __init__(
        self,
        default_config: AgentConfig | None = None,
        extra_tools: list[BaseTool] | None = None,
        blackboard: InMemoryBlackboard | None = None,
    ) -> None:
        self._default_config = default_config or AgentConfig(name="worker")
        self._blackboard = blackboard or InMemoryBlackboard()
        from tools.builtins import CodeExecTool, DocumentWriteTool, NoOpTool, WebSearchTool

        self._registry = ToolRegistry(
            [NoOpTool(), DocumentWriteTool(), WebSearchTool(), CodeExecTool(), *(extra_tools or [])]
        )

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def blackboard(self) -> InMemoryBlackboard:
        return self._blackboard

    def _bb_put(self) -> BlackboardPut:
        async def _put(uri: str, obj: Any) -> None:
            await self._blackboard.put_json(uri, obj)

        return _put

    def create_runtime_agent(self, config: AgentConfig | None = None) -> RuntimeAgent:
        cfg = config or self._default_config
        return RuntimeAgent(cfg, self._registry, blackboard_put=self._bb_put())

    def create_langgraph_runtime_agent(
        self, config: AgentConfig | None = None
    ) -> LangGraphRuntimeAgent:
        cfg = config or self._default_config
        return LangGraphRuntimeAgent(cfg, self._registry, blackboard_put=self._bb_put())
