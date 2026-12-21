"""Tool abstraction and ToolRegistry for OpenSira agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from opensira.engines.base import ToolDefinition


class ToolResult(BaseModel):
    ok: bool
    output: str
    error: str | None = None


class Tool(ABC):
    name: str
    description: str
    parameters: dict[str, Any]
    category: str = "general"

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Run the tool with validated keyword arguments."""


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def definitions(self) -> list[ToolDefinition]:
        return [t.definition() for t in self._tools.values()]

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "category": t.category,
                "parameters": t.parameters,
            }
            for t in self._tools.values()
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        tool = self.get(name)
        if not tool:
            return ToolResult(ok=False, output="", error=f"Unknown tool: {name}")
        try:
            return await tool.execute(**arguments)
        except TypeError as exc:
            return ToolResult(
                ok=False,
                output="",
                error=f"Invalid arguments for '{name}': {exc}",
            )
        except Exception as exc:
            return ToolResult(
                ok=False,
                output="",
                error=f"Tool '{name}' failed: {exc}",
            )
