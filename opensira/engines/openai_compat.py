"""OpenAI-compatible engine adapter (OpenAI, OpenRouter, llama.cpp server, vLLM)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import httpx

from opensira.engines.base import (
    EngineError,
    EngineResponse,
    InferenceEngine,
    Message,
    ToolCall,
    ToolDefinition,
)


class OpenAICompatEngine(InferenceEngine):
    def __init__(
        self,
        provider_name: str,
        base_url: str,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.extra_headers = extra_headers or {}

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def health_check(self) -> tuple[bool, str]:
        if self.provider_name in ("openai", "openrouter") and not self.api_key:
            return False, f"Missing API key for {self.provider_name}"
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(f"{self.base_url}/models", headers=self._headers())
                if resp.status_code < 400:
                    return True, f"{self.provider_name} endpoint ready"
                return False, f"{self.provider_name} returned HTTP {resp.status_code}"
        except Exception as exc:
            return False, f"{self.provider_name} unreachable at {self.base_url}: {exc}"

    async def generate(
        self,
        messages: list[Message],
        model: str,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> EngineResponse:
        if self.provider_name in ("openai", "openrouter") and not self.api_key:
            raise EngineError(f"API key is not configured for provider '{self.provider_name}'.")

        payload: dict[str, Any] = {
            "model": model,
            "messages": [self._format_message(m) for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
            payload["tool_choice"] = "auto"

        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                )
                if resp.status_code >= 400:
                    raise EngineError(
                        f"{self.provider_name} HTTP {resp.status_code}: {resp.text[:400]}"
                    )
                data = resp.json()
        except EngineError:
            raise
        except Exception as exc:
            raise EngineError(f"{self.provider_name} request failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        choices = data.get("choices") or []
        if not choices:
            raise EngineError(f"{self.provider_name} returned empty choices.")

        choice = choices[0]
        msg = choice.get("message", {}) or {}
        raw_calls = msg.get("tool_calls") or []
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {"raw": raw_args}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}

            parsed_calls.append(
                ToolCall(
                    id=tc.get("id") or f"call_{idx}_{uuid.uuid4().hex[:6]}",
                    name=fn.get("name", ""),
                    arguments=args,
                )
            )

        usage = data.get("usage") or {}
        return EngineResponse(
            content=msg.get("content") or "",
            tool_calls=parsed_calls,
            provider=self.provider_name,
            model=model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=latency_ms,
            raw_finish_reason=choice.get("finish_reason"),
        )

    @staticmethod
    def _format_message(m: Message) -> dict[str, Any]:
        if m.role == "tool":
            return {
                "role": "tool",
                "tool_call_id": m.tool_call_id or "call_0",
                "content": m.content,
            }
        if m.role == "assistant" and m.tool_calls:
            return {
                "role": "assistant",
                "content": m.content or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in m.tool_calls
                ],
            }
        return {"role": m.role, "content": m.content}
