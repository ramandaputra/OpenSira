"""Automated unit and integration tests for OpenSira core, tools, ReAct agent, and FastAPI server."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from opensira.agents.react import ReActAgent
from opensira.config import (
    AgentConfig,
    EngineConfig,
    OpenSiraConfig,
    detect_hardware,
    load_config,
    save_config,
)
from opensira.engines.base import (
    EngineError,
    EngineResponse,
    InferenceEngine,
    Message,
    ToolCall,
    ToolDefinition,
)
from opensira.engines.factory import HybridEngineRouter
from opensira.intelligence.registry import ModelRegistry
from opensira.memory.store import LocalStore
from opensira.server.app import create_app
from opensira.tools import build_default_tool_registry


class ScriptedEngine(InferenceEngine):
    """Deterministic fake engine for testing multi-step ReAct loops and hybrid fallback."""

    def __init__(self, responses: list[EngineResponse | Exception], provider_name: str = "mock") -> None:
        self._responses = list(responses)
        self.provider_name = provider_name
        self.calls: list[list[Message]] = []

    async def health_check(self) -> tuple[bool, str]:
        return True, "mock healthy"

    async def generate(
        self,
        messages: list[Message],
        model: str,
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> EngineResponse:
        self.calls.append(list(messages))
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_hardware_detection_and_config_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENSIRA_PROVIDER", raising=False)
    monkeypatch.delenv("OPENSIRA_MODEL", raising=False)
    hw = detect_hardware()
    assert hw.cpu_cores >= 1
    assert hw.ram_gb > 0
    assert hw.recommended_local_model

    cfg_file = tmp_path / "config.toml"
    cfg = OpenSiraConfig(
        engine=EngineConfig(provider="ollama", model="qwen2.5:7b", temperature=0.35),
        agent=AgentConfig(workspace_dir=str(tmp_path), max_steps=6),
        data_dir=str(tmp_path),
    )
    save_config(cfg, cfg_file)
    loaded = load_config(cfg_file)
    assert loaded.engine.model == "qwen2.5:7b"
    assert loaded.engine.temperature == 0.35
    assert loaded.agent.max_steps == 6


def test_model_registry_filtering() -> None:
    reg = ModelRegistry()
    local_models = reg.list_models(locality="local")
    cloud_models = reg.list_models(locality="cloud")
    assert len(local_models) >= 3
    assert len(cloud_models) >= 3
    assert reg.get("ollama", "llama3.2:3b") is not None


@pytest.mark.asyncio
async def test_filesystem_and_terminal_tools(tmp_path: Path) -> None:
    agent_cfg = AgentConfig(workspace_dir=str(tmp_path))
    tools = build_default_tool_registry(agent_cfg)

    w_res = await tools.execute("write_file", {"path": "notes/hello.txt", "content": "Halo OpenSira"})
    assert w_res.ok

    r_res = await tools.execute("read_file", {"path": "notes/hello.txt"})
    assert r_res.ok
    assert r_res.output == "Halo OpenSira"

    # Prevent escaping workspace
    esc_res = await tools.execute("read_file", {"path": "../../secret.txt"})
    assert not esc_res.ok
    assert "escapes workspace" in (esc_res.error or "")

    # Terminal tool
    cmd_res = await tools.execute("run_command", {"command": "echo opensira_ok"})
    assert cmd_res.ok
    assert "opensira_ok" in cmd_res.output

    # Safety policy block
    blocked = await tools.execute("run_command", {"command": "rm -rf /"})
    assert not blocked.ok
    assert "blocked" in (blocked.error or "").lower()


@pytest.mark.asyncio
async def test_hybrid_router_falls_back_on_primary_error() -> None:
    primary = ScriptedEngine([EngineError("Ollama offline")], provider_name="ollama")
    fallback = ScriptedEngine(
        [EngineResponse(content="Answered via fallback", provider="gemini", model="gemini-2.5-flash")],
        provider_name="gemini",
    )
    router = HybridEngineRouter(
        primary=primary,
        primary_model="llama3.2:3b",
        fallback=fallback,
        fallback_model="gemini-2.5-flash",
    )
    res = await router.generate([Message(role="user", content="Hi")])
    assert res.provider == "gemini"
    assert res.content == "Answered via fallback"


@pytest.mark.asyncio
async def test_react_agent_multi_step_tool_loop(tmp_path: Path) -> None:
    (tmp_path / "info.txt").write_text("Project codename: SIRA-01", encoding="utf-8")
    tools = build_default_tool_registry(AgentConfig(workspace_dir=str(tmp_path)))

    engine = ScriptedEngine(
        [
            EngineResponse(
                content="Let me read info.txt first.",
                tool_calls=[ToolCall(id="tc_1", name="read_file", arguments={"path": "info.txt"})],
                provider="ollama",
                model="llama3.2:3b",
                prompt_tokens=40,
                completion_tokens=15,
                latency_ms=120.0,
            ),
            EngineResponse(
                content="The project codename is SIRA-01.",
                provider="ollama",
                model="llama3.2:3b",
                prompt_tokens=80,
                completion_tokens=12,
                latency_ms=95.0,
            ),
        ],
        provider_name="ollama",
    )

    agent = ReActAgent(
        engine=engine,
        tools=tools,
        model="llama3.2:3b",
        system_prompt="You are OpenSira.",
        max_steps=5,
    )
    result = await agent.run("What is the project codename?")
    assert result.status == "completed"
    assert "SIRA-01" in result.answer
    assert result.tool_calls_count == 1
    assert len(result.steps) == 2
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 27


def test_fastapi_endpoints_and_store(tmp_path: Path) -> None:
    cfg = OpenSiraConfig(
        engine=EngineConfig(provider="ollama", model="llama3.2:3b"),
        agent=AgentConfig(workspace_dir=str(tmp_path)),
        data_dir=str(tmp_path),
    )
    store = LocalStore(tmp_path / "test.db")
    app = create_app(config=cfg, store=store, web_dir=tmp_path / "nonexistent_web")
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["hardware"]["ram_gb"] > 0

    r_tools = client.get("/api/tools")
    assert r_tools.status_code == 200
    tool_names = [t["name"] for t in r_tools.json()["tools"]]
    assert "read_file" in tool_names
    assert "run_command" in tool_names
    assert "web_search" in tool_names

    r_sess = client.post("/api/sessions", json={"title": "Test Session"})
    assert r_sess.status_code == 200
    sid = r_sess.json()["id"]

    r_list = client.get("/api/sessions")
    assert any(s["id"] == sid for s in r_list.json()["sessions"])

    r_del = client.delete(f"/api/sessions/{sid}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True


def test_web_ui_static_assets_served(tmp_path: Path) -> None:
    cfg = OpenSiraConfig(
        engine=EngineConfig(provider="ollama", model="llama3.2:3b"),
        agent=AgentConfig(workspace_dir=str(tmp_path)),
        data_dir=str(tmp_path),
    )
    store = LocalStore(tmp_path / "test_web.db")
    app = create_app(config=cfg, store=store)
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "OpenSira" in r_idx.text

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200

    r_dialog = client.get("/dialog")
    assert r_dialog.status_code == 200
    assert "Obrolan Suara" in r_dialog.text
    assert "/static/assets/sira-icon.png" in r_dialog.text

    r_dialog_css = client.get("/static/dialog.css")
    assert r_dialog_css.status_code == 200

    r_dialog_js = client.get("/static/dialog.js")
    assert r_dialog_js.status_code == 200

