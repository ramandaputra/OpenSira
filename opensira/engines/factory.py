"""Engine factory and HybridRouter (local-first with optional cloud fallback)."""

from __future__ import annotations

from opensira.config import OpenSiraConfig, ProviderName
from opensira.engines.base import (
    EngineError,
    EngineResponse,
    InferenceEngine,
    Message,
    ToolDefinition,
)
from opensira.engines.gemini import GeminiEngine
from opensira.engines.ollama import OllamaEngine
from opensira.engines.openai_compat import OpenAICompatEngine


def create_engine(provider: ProviderName, config: OpenSiraConfig) -> InferenceEngine:
    timeout = config.engine.timeout_seconds
    if provider == "ollama":
        return OllamaEngine(
            base_url=config.engine.ollama_base_url,
            timeout_seconds=timeout,
        )
    if provider == "llamacpp":
        return OpenAICompatEngine(
            provider_name="llamacpp",
            base_url=config.engine.llamacpp_base_url,
            api_key=None,
            timeout_seconds=timeout,
        )
    if provider == "openai":
        return OpenAICompatEngine(
            provider_name="openai",
            base_url=config.engine.openai_base_url,
            api_key=config.api_key_for("openai"),
            timeout_seconds=timeout,
        )
    if provider == "openrouter":
        return OpenAICompatEngine(
            provider_name="openrouter",
            base_url=config.engine.openrouter_base_url,
            api_key=config.api_key_for("openrouter"),
            timeout_seconds=timeout,
            extra_headers={
                "HTTP-Referer": "https://opensira.local",
                "X-Title": "OpenSira",
            },
        )
    if provider == "gemini":
        return GeminiEngine(
            api_key=config.api_key_for("gemini"),
            timeout_seconds=timeout,
        )
    raise EngineError(f"Unsupported provider: {provider}")


class HybridEngineRouter(InferenceEngine):
    """Routes requests to primary local engine and falls back to cloud if configured."""

    provider_name = "hybrid"

    def __init__(
        self,
        primary: InferenceEngine,
        primary_model: str,
        fallback: InferenceEngine | None = None,
        fallback_model: str | None = None,
    ) -> None:
        self.primary = primary
        self.primary_model = primary_model
        self.fallback = fallback
        self.fallback_model = fallback_model

    @classmethod
    def from_config(
        cls,
        config: OpenSiraConfig,
        provider_override: ProviderName | None = None,
        model_override: str | None = None,
    ) -> HybridEngineRouter:
        primary_provider = provider_override or config.engine.provider
        primary_model = model_override or config.engine.model
        primary = create_engine(primary_provider, config)

        fallback: InferenceEngine | None = None
        fallback_model: str | None = None
        if config.engine.fallback_provider and config.engine.fallback_model:
            if config.engine.fallback_provider != primary_provider:
                fallback = create_engine(config.engine.fallback_provider, config)
                fallback_model = config.engine.fallback_model

        return cls(
            primary=primary,
            primary_model=primary_model,
            fallback=fallback,
            fallback_model=fallback_model,
        )

    async def health_check(self) -> tuple[bool, str]:
        ok, msg = await self.primary.health_check()
        if ok:
            return True, msg
        if self.fallback:
            fb_ok, fb_msg = await self.fallback.health_check()
            if fb_ok:
                return True, f"Primary unavailable ({msg}); fallback ready ({fb_msg})"
        return False, msg

    async def generate(
        self,
        messages: list[Message],
        model: str | None = None,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> EngineResponse:
        target_model = model or self.primary_model
        try:
            return await self.primary.generate(
                messages=messages,
                model=target_model,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except EngineError as primary_err:
            if self.fallback and self.fallback_model:
                try:
                    return await self.fallback.generate(
                        messages=messages,
                        model=self.fallback_model,
                        tools=tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                except EngineError as fallback_err:
                    raise EngineError(
                        f"Primary ({self.primary.provider_name}) gagal: {primary_err} | "
                        f"Fallback ({self.fallback.provider_name}) juga gagal: {fallback_err}"
                    ) from fallback_err
            raise primary_err
