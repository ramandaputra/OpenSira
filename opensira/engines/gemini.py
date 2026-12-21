"""Google Gemini REST API adapter with function calling support."""

from __future__ import annotations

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


class GeminiEngine(InferenceEngine):
    provider_name = "gemini"
    base_url = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, api_key: str | None, timeout_seconds: float = 120.0) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    async def health_check(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "Missing GEMINI_API_KEY"
        return True, "Gemini API key configured"

    async def generate(
        self,
        messages: list[Message],
        model: str,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> EngineResponse:
        if not self.api_key:
            raise EngineError("GEMINI_API_KEY is not configured.")

        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                system_parts.append(m.content)
            elif m.role == "user":
                contents.append({"role": "user", "parts": [{"text": m.content}]})
            elif m.role == "assistant":
                parts: list[dict[str, Any]] = []
                if m.content:
                    parts.append({"text": m.content})
                for tc in m.tool_calls:
                    fc_part: dict[str, Any] = {
                        "functionCall": {"name": tc.name, "args": tc.arguments}
                    }
                    if tc.thought_signature:
                        fc_part["thoughtSignature"] = tc.thought_signature
                    parts.append(fc_part)
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif m.role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": m.name or "tool",
                                    "response": {"result": m.content},
                                }
                            }
                        ],
                    }
                )

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_parts)}]
            }
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                        for t in tools
                    ]
                }
            ]

        url = f"{self.base_url}/models/{model}:generateContent"
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(
                    url,
                    params={"key": self.api_key},
                    json=payload,
                )
                if resp.status_code >= 400:
                    raise EngineError(f"Gemini HTTP {resp.status_code}: {resp.text[:400]}")
                data = resp.json()
        except EngineError:
            raise
        except Exception as exc:
            raise EngineError(f"Gemini request failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        candidates = data.get("candidates") or []
        if not candidates:
            raise EngineError("Gemini returned no candidates.")

        cand = candidates[0]
        parts = cand.get("content", {}).get("parts", []) or []
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        for idx, part in enumerate(parts):
            if "text" in part:
                text_chunks.append(part["text"])
            if "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_call_{idx}_{uuid.uuid4().hex[:6]}",
                        name=fc.get("name", ""),
                        arguments=fc.get("args", {}) or {},
                        thought_signature=part.get("thoughtSignature"),
                    )
                )

        usage = data.get("usageMetadata") or {}
        return EngineResponse(
            content="\n".join(text_chunks).strip(),
            tool_calls=tool_calls,
            provider=self.provider_name,
            model=model,
            prompt_tokens=int(usage.get("promptTokenCount") or 0),
            completion_tokens=int(usage.get("candidatesTokenCount") or 0),
            latency_ms=latency_ms,
            raw_finish_reason=cand.get("finishReason"),
        )
