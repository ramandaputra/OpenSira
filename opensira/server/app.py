"""FastAPI backend server for OpenSira (Gemini AI + Personal RAG + SSE streaming + static Web UI)."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from opensira import __version__
from opensira.agents.react import ReActAgent
from opensira.agents.router import QueryRouter
from opensira.config import (
    OpenSiraConfig,
    ProviderName,
    detect_hardware,
    load_config,
    save_config,
)
from opensira.engines.base import Message
from opensira.engines.factory import HybridEngineRouter, create_engine
from opensira.intelligence.registry import ModelRegistry, ModelSpec
from opensira.memory.rag import PersonalRAGStore, fetch_gemini_embedding
from opensira.memory.store import LocalStore
from opensira.tools import build_default_tool_registry
from opensira.voice.stt import transcribe_audio_gemini
from opensira.voice.tts import DEFAULT_VOICE, list_voices, synthesize_speech_mp3


class CreateSessionRequest(BaseModel):
    title: str = "New Chat"
    provider: ProviderName | None = None
    model: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None
    provider: ProviderName | None = None
    model: str | None = None


class CreateRAGItemRequest(BaseModel):
    title: str = Field(min_length=1)
    category: str = "catatan"
    content: str = Field(min_length=1)
    schedule_time: str = ""
    tags: str = ""


class SearchRAGRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = 5


class TTSRequest(BaseModel):
    text: str = Field(min_length=1)
    voice: str = DEFAULT_VOICE
    rate: str = "+0%"


class STTRequest(BaseModel):
    audio_base64: str = Field(min_length=16)
    mime_type: str = "audio/webm"


class UpdateConfigRequest(BaseModel):
    provider: ProviderName | None = None
    model: str | None = None
    fallback_provider: ProviderName | None = None
    fallback_model: str | None = None
    clear_fallback: bool = False
    temperature: float | None = None
    max_steps: int | None = None
    workspace_dir: str | None = None
    allow_terminal: bool | None = None
    allow_file_write: bool | None = None
    allow_web_search: bool | None = None
    gemini_api_key: str | None = None


def _upsert_env_file(env_path: Path, key: str, value: str) -> None:
    lines: list[str] = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()
    updated = False
    new_lines: list[str] = []
    for line in lines:
        if line.strip().startswith(f"{key}="):
            new_lines.append(f"{key}={value}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"{key}={value}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def create_app(
    config: OpenSiraConfig | None = None,
    store: LocalStore | None = None,
    rag_store: PersonalRAGStore | None = None,
    web_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="OpenSira API", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    cfg = config or load_config()
    db_file = Path(cfg.data_dir) / "opensira.db"
    db_store = store or LocalStore(db_file)
    personal_rag = rag_store or PersonalRAGStore(db_file)
    registry = ModelRegistry()
    static_dir = web_dir or (Path(__file__).resolve().parent.parent / "web")

    app.state.config = cfg
    app.state.store = db_store
    app.state.rag = personal_rag
    app.state.registry = registry

    def _history_messages(session_id: str) -> list[Message]:
        rows = db_store.get_messages(session_id)
        msgs: list[Message] = []
        for r in rows[-20:]:
            if r["role"] in ("user", "assistant"):
                msgs.append(Message(role=r["role"], content=r["content"]))
        return msgs

    def _build_agent(
        system_prompt: str,
        provider_override: ProviderName | None = None,
        model_override: str | None = None,
    ) -> tuple[ReActAgent, str, str]:
        current_cfg: OpenSiraConfig = app.state.config
        eff_provider = provider_override or current_cfg.engine.provider
        eff_model = model_override or current_cfg.engine.model
        router = HybridEngineRouter.from_config(
            current_cfg,
            provider_override=eff_provider,
            model_override=eff_model,
        )
        tools = build_default_tool_registry(
            current_cfg.agent,
            rag_store=personal_rag,
            gemini_api_key=current_cfg.api_key_for("gemini"),
        )
        agent = ReActAgent(
            engine=router,
            tools=tools,
            model=eff_model,
            system_prompt=system_prompt,
            max_steps=current_cfg.agent.max_steps,
            temperature=current_cfg.engine.temperature,
            max_tokens=current_cfg.engine.max_tokens,
        )
        return agent, eff_provider, eff_model

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        current_cfg: OpenSiraConfig = app.state.config
        router = HybridEngineRouter.from_config(current_cfg)
        engine_ok, engine_detail = await router.health_check()
        hw = detect_hardware()
        return {
            "status": "ok",
            "version": __version__,
            "rag_items_count": personal_rag.count(),
            "engine": {
                "provider": current_cfg.engine.provider,
                "model": current_cfg.engine.model,
                "fallback_provider": current_cfg.engine.fallback_provider,
                "fallback_model": current_cfg.engine.fallback_model,
                "healthy": engine_ok,
                "detail": engine_detail,
            },
            "hardware": hw.model_dump(),
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        current_cfg: OpenSiraConfig = app.state.config
        return {
            "engine": current_cfg.engine.model_dump(),
            "agent": current_cfg.agent.model_dump(),
            "server": current_cfg.server.model_dump(),
            "api_keys_configured": {
                "gemini": bool(current_cfg.api_key_for("gemini")),
                "openai": bool(current_cfg.api_key_for("openai")),
                "openrouter": bool(current_cfg.api_key_for("openrouter")),
            },
        }

    @app.put("/api/config")
    async def update_config(req: UpdateConfigRequest) -> dict[str, Any]:
        current_cfg: OpenSiraConfig = app.state.config
        if req.provider is not None:
            current_cfg.engine.provider = req.provider
        if req.model is not None:
            current_cfg.engine.model = req.model
        if req.clear_fallback:
            current_cfg.engine.fallback_provider = None
            current_cfg.engine.fallback_model = None
        else:
            if req.fallback_provider is not None:
                current_cfg.engine.fallback_provider = req.fallback_provider
            if req.fallback_model is not None:
                current_cfg.engine.fallback_model = req.fallback_model
        if req.temperature is not None:
            current_cfg.engine.temperature = max(0.0, min(2.0, req.temperature))
        if req.max_steps is not None:
            current_cfg.agent.max_steps = max(1, min(20, req.max_steps))
        if req.workspace_dir is not None:
            p = Path(req.workspace_dir).expanduser()
            if not p.exists() or not p.is_dir():
                raise HTTPException(status_code=400, detail="workspace_dir must be an existing directory.")
            current_cfg.agent.workspace_dir = str(p.resolve())
        if req.allow_terminal is not None:
            current_cfg.agent.allow_terminal = req.allow_terminal
        if req.allow_file_write is not None:
            current_cfg.agent.allow_file_write = req.allow_file_write
        if req.allow_web_search is not None:
            current_cfg.agent.allow_web_search = req.allow_web_search
        if req.gemini_api_key is not None and req.gemini_api_key.strip():
            key_val = req.gemini_api_key.strip()
            os.environ["GEMINI_API_KEY"] = key_val
            _upsert_env_file(Path.cwd() / ".env", "GEMINI_API_KEY", key_val)

        save_config(current_cfg)
        return await get_config()

    @app.get("/api/models")
    async def list_models() -> dict[str, Any]:
        current_cfg: OpenSiraConfig = app.state.config
        ollama = create_engine("ollama", current_cfg)
        installed_ollama = await ollama.list_available_models()

        models = list(registry.list_models())
        known_ollama_ids = {m.id for m in models if m.provider == "ollama"}
        for tag in installed_ollama:
            if tag not in known_ollama_ids:
                models.append(
                    ModelSpec(
                        id=tag,
                        provider="ollama",
                        display_name=f"{tag} (Installed Local)",
                        locality="local",
                        context_length=32768,
                        notes="Discovered from local Ollama runtime.",
                    )
                )

        return {
            "active_provider": current_cfg.engine.provider,
            "active_model": current_cfg.engine.model,
            "installed_ollama_models": installed_ollama,
            "models": [m.model_dump() for m in models],
        }

    @app.get("/api/tools")
    async def list_tools() -> dict[str, Any]:
        current_cfg: OpenSiraConfig = app.state.config
        tools = build_default_tool_registry(
            current_cfg.agent,
            rag_store=personal_rag,
            gemini_api_key=current_cfg.api_key_for("gemini"),
        )
        return {
            "workspace_dir": current_cfg.agent.workspace_dir,
            "tools": tools.list_tools(),
        }

    # ---- Personal RAG Endpoints ----

    @app.get("/api/rag/items")
    async def list_rag_items(category: str | None = None) -> dict[str, Any]:
        return {"items": personal_rag.list_items(category=category)}

    @app.post("/api/rag/items")
    async def create_rag_item(req: CreateRAGItemRequest) -> dict[str, Any]:
        current_cfg: OpenSiraConfig = app.state.config
        emb = await fetch_gemini_embedding(
            f"{req.title} {req.category} {req.schedule_time} {req.content}",
            current_cfg.api_key_for("gemini"),
        )
        return personal_rag.add_item(
            title=req.title,
            category=req.category,
            content=req.content,
            schedule_time=req.schedule_time,
            tags=req.tags,
            embedding=emb,
        )

    @app.delete("/api/rag/items/{item_id}")
    async def delete_rag_item(item_id: str) -> dict[str, Any]:
        deleted = personal_rag.delete_item(item_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="RAG item not found")
        return {"deleted": True, "id": item_id}

    @app.post("/api/rag/search")
    async def search_rag_items(req: SearchRAGRequest) -> dict[str, Any]:
        current_cfg: OpenSiraConfig = app.state.config
        emb = await fetch_gemini_embedding(req.query, current_cfg.api_key_for("gemini"))
        matches = personal_rag.search(
            query=req.query,
            top_k=max(1, min(req.top_k, 10)),
            query_embedding=emb,
        )
        return {"query": req.query, "matches": matches}

    @app.post("/api/rag/seed")
    async def seed_rag_items() -> dict[str, Any]:
        created = personal_rag.seed_examples()
        return {"created": len(created), "items": created}

    # ---- Voice (Neural TTS) Endpoints ----

    @app.get("/api/voice/voices")
    async def get_voices() -> dict[str, Any]:
        return {"default_voice": DEFAULT_VOICE, "voices": list_voices()}

    @app.post("/api/voice/tts")
    async def voice_tts(req: TTSRequest) -> Response:
        try:
            audio_bytes = await synthesize_speech_mp3(
                text=req.text,
                voice=req.voice,
                rate=req.rate,
            )
            if not audio_bytes:
                raise HTTPException(status_code=400, detail="No speakable text provided.")
            return Response(content=audio_bytes, media_type="audio/mpeg")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"TTS synthesis failed: {exc}") from exc

    @app.post("/api/voice/stt")
    async def voice_stt(req: STTRequest) -> dict[str, Any]:
        current_cfg: OpenSiraConfig = app.state.config
        try:
            text = await transcribe_audio_gemini(
                audio_base64=req.audio_base64,
                mime_type=req.mime_type,
                api_key=current_cfg.api_key_for("gemini"),
                model=current_cfg.engine.model if current_cfg.engine.provider == "gemini" else "gemini-3.5-flash-lite",
            )
            return {"text": text}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"STT transcription failed: {exc}") from exc

    # ---- Sessions & Traces ----

    @app.get("/api/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {"sessions": db_store.list_sessions()}

    @app.post("/api/sessions")
    async def create_session(req: CreateSessionRequest) -> dict[str, Any]:
        current_cfg: OpenSiraConfig = app.state.config
        session = db_store.create_session(
            title=req.title.strip() or "New Chat",
            provider=req.provider or current_cfg.engine.provider,
            model=req.model or current_cfg.engine.model,
        )
        return session

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        session = db_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        return {
            "session": session,
            "messages": db_store.get_messages(session_id),
        }

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        deleted = db_store.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"deleted": True, "id": session_id}

    @app.get("/api/traces")
    async def list_traces(limit: int = 30) -> dict[str, Any]:
        return {"traces": db_store.list_traces(limit=max(1, min(limit, 100)))}

    # ---- Chat with Gemini AI + Personal RAG Router ----

    @app.post("/api/chat")
    async def chat_sync(req: ChatRequest) -> dict[str, Any]:
        current_cfg: OpenSiraConfig = app.state.config
        q_router = QueryRouter(personal_rag, gemini_api_key=current_cfg.api_key_for("gemini"))
        route = await q_router.route(req.message, current_cfg.agent.system_prompt)

        agent, eff_provider, eff_model = _build_agent(
            system_prompt=route.augmented_system_prompt,
            provider_override=req.provider,
            model_override=req.model,
        )
        session_id = req.session_id
        if not session_id or not db_store.get_session(session_id):
            title = req.message.strip()[:50] or "New Chat"
            session = db_store.create_session(
                title=title, provider=eff_provider, model=eff_model
            )
            session_id = session["id"]

        history = _history_messages(session_id)
        db_store.add_message(session_id, "user", req.message)

        res = await agent.run(user_input=req.message, history=history)
        if res.status != "error":
            db_store.add_message(session_id, "assistant", res.answer)
            db_store.touch_session(session_id, provider=res.provider, model=res.model)

        trace = db_store.record_trace(
            session_id=session_id,
            provider=res.provider,
            model=res.model,
            steps=res.steps,
            tool_calls_count=res.tool_calls_count,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            total_latency_ms=res.total_latency_ms,
            status=res.status,
            error=res.error,
        )
        return {
            "session_id": session_id,
            "route": {
                "source": route.source,
                "reason": route.reason,
                "rag_matches": route.rag_matches,
            },
            "result": res.model_dump(),
            "trace_id": trace["id"],
        }

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        current_cfg: OpenSiraConfig = app.state.config
        q_router = QueryRouter(personal_rag, gemini_api_key=current_cfg.api_key_for("gemini"))
        route = await q_router.route(req.message, current_cfg.agent.system_prompt)

        agent, eff_provider, eff_model = _build_agent(
            system_prompt=route.augmented_system_prompt,
            provider_override=req.provider,
            model_override=req.model,
        )
        session_id = req.session_id
        if not session_id or not db_store.get_session(session_id):
            title = req.message.strip()[:50] or "New Chat"
            session = db_store.create_session(
                title=title, provider=eff_provider, model=eff_model
            )
            session_id = session["id"]

        history = _history_messages(session_id)
        db_store.add_message(session_id, "user", req.message)

        async def event_generator() -> AsyncIterator[str]:
            yield f"data: {json.dumps({'type': 'session', 'session_id': session_id})}\n\n"
            yield f"data: {json.dumps({'type': 'route', 'data': {'source': route.source, 'reason': route.reason, 'rag_matches': route.rag_matches}})}\n\n"
            async for event in agent.run_stream(user_input=req.message, history=history):
                if event.type == "final_answer":
                    d = event.data
                    db_store.add_message(session_id, "assistant", d["answer"])
                    db_store.touch_session(
                        session_id, provider=d["provider"], model=d["model"]
                    )
                    trace = db_store.record_trace(
                        session_id=session_id,
                        provider=d["provider"],
                        model=d["model"],
                        steps=d["steps"],
                        tool_calls_count=d["tool_calls_count"],
                        prompt_tokens=d["prompt_tokens"],
                        completion_tokens=d["completion_tokens"],
                        total_latency_ms=d["total_latency_ms"],
                        status=d["status"],
                    )
                    payload = event.model_dump()
                    payload["data"]["trace_id"] = trace["id"]
                    payload["data"]["session_id"] = session_id
                    payload["data"]["source"] = route.source
                    payload["data"]["rag_matches"] = route.rag_matches
                    yield f"data: {json.dumps(payload)}\n\n"
                elif event.type == "error":
                    d = event.data
                    db_store.record_trace(
                        session_id=session_id,
                        provider=d["provider"],
                        model=d["model"],
                        steps=d.get("steps", []),
                        tool_calls_count=0,
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_latency_ms=d.get("total_latency_ms", 0.0),
                        status="error",
                        error=d["error"],
                    )
                    yield f"data: {json.dumps(event.model_dump())}\n\n"
                else:
                    yield f"data: {json.dumps(event.model_dump())}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def index() -> Any:
            index_file = static_dir / "index.html"
            if index_file.exists():
                return FileResponse(index_file)
            return JSONResponse({"message": "OpenSira API is running. Web UI not built yet."})

        @app.get("/dialog", include_in_schema=False)
        async def dialog_page() -> Any:
            dialog_file = static_dir / "dialog.html"
            if dialog_file.exists():
                return FileResponse(dialog_file)
            raise HTTPException(status_code=404, detail="Dialog page not found.")
    else:
        @app.get("/", include_in_schema=False)
        async def index_fallback() -> dict[str, str]:
            return {
                "name": "OpenSira",
                "version": __version__,
                "docs": "/docs",
                "health": "/api/health",
            }

    return app
