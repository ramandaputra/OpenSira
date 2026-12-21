"""Terminal command execution tool with timeout and basic safety checks."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from opensira.tools.base import Tool, ToolResult

_BLOCKED_PATTERNS = [
    re.compile(r"\brm\s+-rf\s+/(?:\s|$)", re.IGNORECASE),
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\bshutdown\b", re.IGNORECASE),
    re.compile(r"\bdel\s+/[sfq].*c:\\windows", re.IGNORECASE),
]


class TerminalTool(Tool):
    name = "run_command"
    category = "terminal"
    description = "Run a shell command inside the workspace directory and return stdout/stderr."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Shell command to execute.",
            },
            "timeout_seconds": {
                "type": "integer",
                "description": "Timeout in seconds (default 15, max 60).",
            },
        },
        "required": ["command"],
    }

    def __init__(self, workspace_dir: str | Path) -> None:
        self.workspace = Path(workspace_dir)

    async def execute(self, command: str, timeout_seconds: int = 15) -> ToolResult:
        for pattern in _BLOCKED_PATTERNS:
            if pattern.search(command):
                return ToolResult(
                    ok=False,
                    output="",
                    error="Command blocked by safety policy.",
                )

        timeout = max(1, min(int(timeout_seconds), 60))
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(self.workspace.resolve()),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                return ToolResult(
                    ok=False,
                    output="",
                    error=f"Command timed out after {timeout}s.",
                )

            stdout = stdout_b.decode("utf-8", errors="replace").strip()
            stderr = stderr_b.decode("utf-8", errors="replace").strip()
            combined = "\n".join(part for part in (stdout, stderr) if part)
            if len(combined) > 6000:
                combined = combined[:6000] + "\n... [output truncated]"

            if proc.returncode == 0:
                return ToolResult(ok=True, output=combined or "(command exited with 0)")
            return ToolResult(
                ok=False,
                output=combined,
                error=f"Command exited with code {proc.returncode}",
            )
        except Exception as exc:
            return ToolResult(ok=False, output="", error=str(exc))
