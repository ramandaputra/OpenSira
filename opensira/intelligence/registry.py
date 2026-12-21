"""ModelRegistry cataloging local-first and cloud models with resource metadata."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ModelSpec(BaseModel):
    id: str
    provider: Literal["ollama", "llamacpp", "openai", "gemini", "openrouter"]
    display_name: str
    locality: Literal["local", "cloud"]
    context_length: int
    supports_tools: bool = True
    min_ram_gb: float = 0.0
    notes: str = ""


BUILTIN_MODELS: list[ModelSpec] = [
    # Local-first (Ollama / llama.cpp)
    ModelSpec(
        id="qwen2.5:1.5b",
        provider="ollama",
        display_name="Qwen 2.5 1.5B (Local)",
        locality="local",
        context_length=32768,
        min_ram_gb=2.0,
        notes="Lightweight local model for low-RAM machines.",
    ),
    ModelSpec(
        id="llama3.2:3b",
        provider="ollama",
        display_name="Llama 3.2 3B (Local)",
        locality="local",
        context_length=131072,
        min_ram_gb=4.0,
        notes="Balanced fast local model with tool calling support.",
    ),
    ModelSpec(
        id="qwen2.5:7b",
        provider="ollama",
        display_name="Qwen 2.5 7B (Local)",
        locality="local",
        context_length=32768,
        min_ram_gb=8.0,
        notes="Strong coding and tool-use accuracy on 8GB+ VRAM/RAM.",
    ),
    ModelSpec(
        id="qwen2.5:14b",
        provider="ollama",
        display_name="Qwen 2.5 14B (Local)",
        locality="local",
        context_length=32768,
        min_ram_gb=16.0,
        notes="High-capability local reasoning model.",
    ),
    ModelSpec(
        id="local-model",
        provider="llamacpp",
        display_name="llama.cpp Server (Local)",
        locality="local",
        context_length=32768,
        min_ram_gb=4.0,
        notes="Connects to a running llama-server OpenAI-compatible endpoint.",
    ),
    # Optional Cloud Providers
    ModelSpec(
        id="gemini-3.5-flash-lite",
        provider="gemini",
        display_name="Gemini 3.5 Flash Lite (Cloud)",
        locality="cloud",
        context_length=1048576,
        notes="Fast cloud model via GEMINI_API_KEY.",
    ),
    ModelSpec(
        id="gpt-4o-mini",
        provider="openai",
        display_name="GPT-4o Mini (Cloud)",
        locality="cloud",
        context_length=128000,
        notes="Cost-efficient OpenAI model via OPENAI_API_KEY.",
    ),
    ModelSpec(
        id="anthropic/claude-3.5-sonnet",
        provider="openrouter",
        display_name="Claude 3.5 Sonnet (OpenRouter)",
        locality="cloud",
        context_length=200000,
        notes="Routed via OPENROUTER_API_KEY.",
    ),
]


class ModelRegistry:
    """Registry of known local and cloud models plus runtime-discovered local models."""

    def __init__(self, models: list[ModelSpec] | None = None) -> None:
        self._models: dict[tuple[str, str], ModelSpec] = {}
        for m in models if models is not None else BUILTIN_MODELS:
            self.register(m)

    def register(self, spec: ModelSpec) -> None:
        self._models[(spec.provider, spec.id)] = spec

    def get(self, provider: str, model_id: str) -> ModelSpec | None:
        return self._models.get((provider, model_id))

    def list_models(
        self,
        provider: str | None = None,
        locality: Literal["local", "cloud"] | None = None,
    ) -> list[ModelSpec]:
        result = list(self._models.values())
        if provider:
            result = [m for m in result if m.provider == provider]
        if locality:
            result = [m for m in result if m.locality == locality]
        return result
