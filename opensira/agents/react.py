"""Multi-step ReAct agent loop with tool execution, streaming events, and trace metrics."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel, Field

from opensira.engines.base import (
    EngineError,
    InferenceEngine,
    Message,
    ToolCall,
)
from opensira.tools.base import ToolRegistry


class AgentEvent(BaseModel):
    type: Literal[
        "step_start",
        "thought",
        "tool_call",
        "tool_result",
        "final_answer",
        "error",
    ]
    step: int
    data: dict[str, Any] = Field(default_factory=dict)


class AgentRunResult(BaseModel):
    answer: str
    provider: str
    model: str
    steps: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_ms: float = 0.0
    status: Literal["completed", "max_steps", "error"] = "completed"
    error: str | None = None


class ReActAgent:
    """Executes an iterative Reason + Act loop against any InferenceEngine and ToolRegistry."""

    def __init__(
        self,
        engine: InferenceEngine,
        tools: ToolRegistry,
        model: str,
        system_prompt: str,
        max_steps: int = 8,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> None:
        self.engine = engine
        self.tools = tools
        self.model = model
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def run_stream(
        self,
        user_input: str,
        history: list[Message] | None = None,
    ) -> AsyncIterator[AgentEvent]:
        messages: list[Message] = [Message(role="system", content=self.system_prompt)]
        if history:
            messages.extend(history)
        messages.append(Message(role="user", content=user_input))

        tool_defs = self.tools.definitions()
        t_start = time.perf_counter()
        total_prompt = 0
        total_completion = 0
        total_tool_calls = 0
        used_provider = self.engine.provider_name
        used_model = self.model
        trace_steps: list[dict[str, Any]] = []

        for step in range(1, self.max_steps + 1):
            yield AgentEvent(type="step_start", step=step, data={"max_steps": self.max_steps})

            try:
                resp = await self.engine.generate(
                    messages=messages,
                    model=self.model,
                    tools=tool_defs or None,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except EngineError as exc:
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                yield AgentEvent(
                    type="error",
                    step=step,
                    data={
                        "error": str(exc),
                        "provider": used_provider,
                        "model": used_model,
                        "total_latency_ms": total_ms,
                        "steps": trace_steps,
                    },
                )
                return

            used_provider = resp.provider
            used_model = resp.model
            total_prompt += resp.prompt_tokens
            total_completion += resp.completion_tokens

            step_record: dict[str, Any] = {
                "step": step,
                "provider": resp.provider,
                "model": resp.model,
                "latency_ms": resp.latency_ms,
                "thought": resp.content,
                "tool_calls": [],
            }

            if resp.tool_calls:
                if resp.content.strip():
                    yield AgentEvent(
                        type="thought",
                        step=step,
                        data={"content": resp.content.strip(), "latency_ms": resp.latency_ms},
                    )

                messages.append(
                    Message(
                        role="assistant",
                        content=resp.content,
                        tool_calls=resp.tool_calls,
                    )
                )

                for tc in resp.tool_calls:
                    total_tool_calls += 1
                    yield AgentEvent(
                        type="tool_call",
                        step=step,
                        data={"id": tc.id, "name": tc.name, "arguments": tc.arguments},
                    )

                    t_tool = time.perf_counter()
                    result = await self.tools.execute(tc.name, tc.arguments)
                    tool_ms = round((time.perf_counter() - t_tool) * 1000.0, 2)

                    obs_text = (
                        result.output
                        if result.ok
                        else f"ERROR: {result.error}\n{result.output}".strip()
                    )
                    messages.append(
                        Message(
                            role="tool",
                            content=obs_text,
                            tool_call_id=tc.id,
                            name=tc.name,
                        )
                    )

                    tc_record = {
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "ok": result.ok,
                        "output": result.output[:2000],
                        "error": result.error,
                        "latency_ms": tool_ms,
                    }
                    step_record["tool_calls"].append(tc_record)

                    yield AgentEvent(
                        type="tool_result",
                        step=step,
                        data=tc_record,
                    )

                trace_steps.append(step_record)
                continue

            # No tool calls -> final answer
            trace_steps.append(step_record)
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            yield AgentEvent(
                type="final_answer",
                step=step,
                data={
                    "answer": resp.content.strip(),
                    "provider": used_provider,
                    "model": used_model,
                    "prompt_tokens": total_prompt,
                    "completion_tokens": total_completion,
                    "tool_calls_count": total_tool_calls,
                    "total_latency_ms": total_ms,
                    "status": "completed",
                    "steps": trace_steps,
                },
            )
            return

        # Reached max_steps without a final answer
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        yield AgentEvent(
            type="final_answer",
            step=self.max_steps,
            data={
                "answer": (
                    "Reached maximum reasoning steps without a final answer. "
                    "Try narrowing the request or increasing max_steps."
                ),
                "provider": used_provider,
                "model": used_model,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "tool_calls_count": total_tool_calls,
                "total_latency_ms": total_ms,
                "status": "max_steps",
                "steps": trace_steps,
            },
        )

    async def run(
        self,
        user_input: str,
        history: list[Message] | None = None,
    ) -> AgentRunResult:
        result: AgentRunResult | None = None
        async for event in self.run_stream(user_input=user_input, history=history):
            if event.type == "final_answer":
                d = event.data
                result = AgentRunResult(
                    answer=d["answer"],
                    provider=d["provider"],
                    model=d["model"],
                    steps=d["steps"],
                    tool_calls_count=d["tool_calls_count"],
                    prompt_tokens=d["prompt_tokens"],
                    completion_tokens=d["completion_tokens"],
                    total_latency_ms=d["total_latency_ms"],
                    status=d["status"],
                )
            elif event.type == "error":
                d = event.data
                result = AgentRunResult(
                    answer="",
                    provider=d["provider"],
                    model=d["model"],
                    steps=d["steps"],
                    total_latency_ms=d["total_latency_ms"],
                    status="error",
                    error=d["error"],
                )
        if result is None:
            return AgentRunResult(
                answer="",
                provider=self.engine.provider_name,
                model=self.model,
                status="error",
                error="Agent terminated without output.",
            )
        return result
