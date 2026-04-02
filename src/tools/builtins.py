"""Stub tools for MVP wiring."""

from __future__ import annotations

from typing import Any

from tools.base import BaseTool


class NoOpTool(BaseTool):
    @property
    def name(self) -> str:
        return "noop"

    @property
    def description(self) -> str:
        return "No operation; returns arguments echo."

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "echo": arguments}


class DocumentWriteTool(BaseTool):
    @property
    def name(self) -> str:
        return "document_write"

    @property
    def description(self) -> str:
        return "Write or update a markdown document on the blackboard (stub)."

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"written": True, "path": arguments.get("path", "artifact.md")}


class WebSearchTool(BaseTool):
    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web (stub — replace with real API)."

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        q = arguments.get("query", "")
        return {"results": [f"stub result for: {q}"]}


class CodeExecTool(BaseTool):
    @property
    def name(self) -> str:
        return "code_exec"

    @property
    def description(self) -> str:
        return "Execute code in a sandbox (stub — replace with safe runner)."

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"stdout": "stub", "code": arguments.get("code", "")}
