"""Ollama local inference engine adapter (/api/chat and /api/tags)."""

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


class OllamaEngine(InferenceEngine):
    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def health_check(self) -> tuple[bool, str]:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                models = resp.json().get("models", [])
                return True, f"Ollama online ({len(models)} local model(s))"
        except Exception as exc:
            return False, f"Ollama unreachable at {self.base_url}: {exc}"

    async def list_available_models(self) -> list[str]:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                return [m["name"] for m in resp.json().get("models", []) if "name" in m]
        except Exception:
            return []

    async def generate(
        self,
        messages: list[Message],
        model: str,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> EngineResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [self._format_message(m) for m in messages],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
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

        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                if resp.status_code >= 400:
                    raise EngineError(f"Ollama HTTP {resp.status_code}: {resp.text[:400]}")
                data = resp.json()
        except EngineError:
            raise
        except Exception as exc:
            raise EngineError(f"Ollama request failed ({self.base_url}): {exc}") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        msg = data.get("message", {}) or {}
        raw_calls = msg.get("tool_calls") or []
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw": args}
            parsed_calls.append(
                ToolCall(
                    id=tc.get("id") or f"ollama_call_{idx}_{uuid.uuid4().hex[:6]}",
                    name=fn.get("name", ""),
                    arguments=args if isinstance(args, dict) else {},
                )
            )

        return EngineResponse(
            content=msg.get("content") or "",
            tool_calls=parsed_calls,
            provider=self.provider_name,
            model=model,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            latency_ms=latency_ms,
            raw_finish_reason=data.get("done_reason"),
        )

    @staticmethod
    def _format_message(m: Message) -> dict[str, Any]:
        out: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.role == "assistant" and m.tool_calls:
            out["tool_calls"] = [
                {
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments,
                    }
                }
                for tc in m.tool_calls
            ]
        if m.role == "tool" and m.name:
            out["name"] = m.name
        return out
