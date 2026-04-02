"""Tool registry."""

from __future__ import annotations

from collections.abc import Iterable

from tools.base import BaseTool


class ToolRegistry:
    def __init__(self, tools: Iterable[BaseTool] | None = None) -> None:
        self._by_name: dict[str, BaseTool] = {}
        if tools:
            for t in tools:
                self.register(t)

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._by_name:
            raise ValueError(f"Duplicate tool name: {tool.name}")
        self._by_name[tool.name] = tool

    def resolve(self, name: str) -> BaseTool:
        if name not in self._by_name:
            raise KeyError(f"Unknown tool: {name}")
        return self._by_name[name]

    def resolve_many(self, names: tuple[str, ...]) -> list[BaseTool]:
        return [self.resolve(n) for n in names]
