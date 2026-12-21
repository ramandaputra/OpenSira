"""Unified InferenceEngine abstraction for local and cloud LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought_signature: str | None = None


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class ToolDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


class EngineResponse(BaseModel):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    raw_finish_reason: str | None = None


class EngineError(RuntimeError):
    """Raised when an inference backend fails or is unreachable."""


class InferenceEngine(ABC):
    """Abstract base class implemented by all local and cloud inference backends."""

    provider_name: str = "base"

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        model: str,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> EngineResponse:
        """Run a single chat completion turn (optionally returning tool calls)."""

    @abstractmethod
    async def health_check(self) -> tuple[bool, str]:
        """Return (is_healthy, detail_message)."""

    async def list_available_models(self) -> list[str]:
        """Optional dynamic model discovery (e.g., Ollama installed tags)."""
        return []
