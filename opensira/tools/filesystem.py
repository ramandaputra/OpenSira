"""Workspace-scoped filesystem tools (list_directory, read_file, write_file)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from opensira.tools.base import Tool, ToolResult


def _resolve_within_workspace(workspace: Path, raw_path: str) -> Path:
    root = workspace.resolve()
    target = (root / raw_path).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Path '{raw_path}' escapes workspace root '{root}'.")
    return target


class ListDirectoryTool(Tool):
    name = "list_directory"
    category = "filesystem"
    description = "List files and folders inside a directory within the workspace."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative directory path inside workspace (default '.').",
            }
        },
        "required": [],
    }

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace = Path(workspace_dir)

    async def execute(self, path: str = ".") -> ToolResult:
        try:
            target = _resolve_within_workspace(self.workspace, path)
            if not target.exists():
                return ToolResult(ok=False, output="", error=f"Directory not found: {path}")
            if not target.is_dir():
                return ToolResult(ok=False, output="", error=f"Not a directory: {path}")

            entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            lines: list[str] = []
            for entry in entries[:200]:
                marker = "/" if entry.is_dir() else ""
                size = "" if entry.is_dir() else f" ({entry.stat().st_size} B)"
                lines.append(f"{entry.name}{marker}{size}")

            if not lines:
                return ToolResult(ok=True, output="(empty directory)")
            return ToolResult(ok=True, output="\n".join(lines))
        except Exception as exc:
            return ToolResult(ok=False, output="", error=str(exc))


class ReadFileTool(Tool):
    name = "read_file"
    category = "filesystem"
    description = "Read text content from a file inside the workspace."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file inside workspace.",
            },
            "max_chars": {
                "type": "integer",
                "description": "Maximum characters to return (default 8000).",
            },
        },
        "required": ["path"],
    }

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace = Path(workspace_dir)

    async def execute(self, path: str, max_chars: int = 8000) -> ToolResult:
        try:
            target = _resolve_within_workspace(self.workspace, path)
            if not target.exists():
                return ToolResult(ok=False, output="", error=f"File not found: {path}")
            if not target.is_file():
                return ToolResult(ok=False, output="", error=f"Not a file: {path}")

            text = target.read_text(encoding="utf-8", errors="replace")
            if len(text) > max_chars:
                text = text[:max_chars] + f"\n\n... [truncated at {max_chars} chars]"
            return ToolResult(ok=True, output=text)
        except Exception as exc:
            return ToolResult(ok=False, output="", error=str(exc))


class WriteFileTool(Tool):
    name = "write_file"
    category = "filesystem"
    description = "Create or overwrite a text file inside the workspace."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to write inside workspace.",
            },
            "content": {
                "type": "string",
                "description": "Full text content to write.",
            },
        },
        "required": ["path", "content"],
    }

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace = Path(workspace_dir)

    async def execute(self, path: str, content: str) -> ToolResult:
        try:
            target = _resolve_within_workspace(self.workspace, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return ToolResult(
                ok=True,
                output=f"Wrote {len(content)} characters to {path}.",
            )
        except Exception as exc:
            return ToolResult(ok=False, output="", error=str(exc))
