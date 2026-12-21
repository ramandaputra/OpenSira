"""Built-in tool catalog builder for OpenSira."""

from opensira.config import AgentConfig
from opensira.memory.rag import PersonalRAGStore
from opensira.tools.base import Tool, ToolRegistry, ToolResult
from opensira.tools.filesystem import ListDirectoryTool, ReadFileTool, WriteFileTool
from opensira.tools.rag_tools import SavePersonalReminderTool, SearchPersonalRAGTool
from opensira.tools.terminal import TerminalTool
from opensira.tools.web_search import FetchUrlTool, WebSearchTool


def build_default_tool_registry(
    agent_cfg: AgentConfig,
    rag_store: PersonalRAGStore | None = None,
    gemini_api_key: str | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()
    if rag_store is not None:
        registry.register(SearchPersonalRAGTool(rag_store, gemini_api_key=gemini_api_key))
        registry.register(SavePersonalReminderTool(rag_store, gemini_api_key=gemini_api_key))
    registry.register(ListDirectoryTool(agent_cfg.workspace_dir))
    registry.register(ReadFileTool(agent_cfg.workspace_dir))
    if agent_cfg.allow_file_write:
        registry.register(WriteFileTool(agent_cfg.workspace_dir))
    if agent_cfg.allow_terminal:
        registry.register(TerminalTool(agent_cfg.workspace_dir))
    if agent_cfg.allow_web_search:
        registry.register(WebSearchTool())
        registry.register(FetchUrlTool())
    return registry


__all__ = [
    "FetchUrlTool",
    "ListDirectoryTool",
    "ReadFileTool",
    "SavePersonalReminderTool",
    "SearchPersonalRAGTool",
    "TerminalTool",
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "WebSearchTool",
    "WriteFileTool",
    "build_default_tool_registry",
]
