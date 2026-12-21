"""Tests for Personal RAG store, Gemini vs RAG QueryRouter, RAG tools, and FastAPI RAG endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from opensira.agents.router import QueryRouter
from opensira.config import AgentConfig, EngineConfig, OpenSiraConfig
from opensira.memory.rag import PersonalRAGStore
from opensira.memory.store import LocalStore
from opensira.server.app import create_app
from opensira.tools import build_default_tool_registry


@pytest.mark.asyncio
async def test_query_router_separates_personal_rag_vs_general_gemini(tmp_path: Path) -> None:
    rag = PersonalRAGStore(tmp_path / "rag.db")
    rag.add_item(
        title="Jadwal Makan Harian",
        category="jadwal_makan",
        schedule_time="07:00, 12:30, 19:00",
        content="Sarapan jam 07:00, makan siang jam 12:30, makan malam jam 19:00.",
    )
    rag.add_item(
        title="Pengingat Obat Malam",
        category="obat",
        schedule_time="20:00",
        content="Minum obat resep malam pukul 20:00 setelah makan malam.",
    )

    router = QueryRouter(rag_store=rag, gemini_api_key=None)

    # Personal medication query -> RAG
    med_route = await router.route("Jam berapa saya harus minum obat malam?", "Base prompt")
    assert med_route.source == "rag"
    assert len(med_route.rag_matches) >= 1
    assert med_route.rag_matches[0]["category"] == "obat"
    assert "PERSONAL RAG CONTEXT" in med_route.augmented_system_prompt

    # Personal meal schedule query -> RAG
    meal_route = await router.route("Kapan jadwal makan siang saya?", "Base prompt")
    assert meal_route.source == "rag"
    assert any(m["category"] == "jadwal_makan" for m in meal_route.rag_matches)

    # General knowledge query -> Gemini AI
    gen_route = await router.route("Jelaskan apa itu fotosintesis pada tumbuhan", "Base prompt")
    assert gen_route.source == "gemini"
    assert gen_route.rag_matches == []
    assert "GENERAL GEMINI AI" in gen_route.augmented_system_prompt


@pytest.mark.asyncio
async def test_rag_tools_save_and_search(tmp_path: Path) -> None:
    rag = PersonalRAGStore(tmp_path / "rag_tools.db")
    tools = build_default_tool_registry(AgentConfig(workspace_dir=str(tmp_path)), rag_store=rag)

    save_res = await tools.execute(
        "save_personal_reminder",
        {
            "title": "Obat Vitamin D3",
            "category": "obat",
            "schedule_time": "08:00",
            "content": "Minum Vitamin D3 1000 IU setelah sarapan.",
        },
    )
    assert save_res.ok
    assert "Tersimpan" in save_res.output

    search_res = await tools.execute("search_personal_rag", {"query": "vitamin setelah sarapan"})
    assert search_res.ok
    assert "Vitamin D3" in search_res.output


def test_rag_api_endpoints(tmp_path: Path) -> None:
    cfg = OpenSiraConfig(
        engine=EngineConfig(provider="gemini", model="gemini-2.5-flash"),
        agent=AgentConfig(workspace_dir=str(tmp_path)),
        data_dir=str(tmp_path),
    )
    db_file = tmp_path / "api_rag.db"
    app = create_app(
        config=cfg,
        store=LocalStore(db_file),
        rag_store=PersonalRAGStore(db_file),
    )
    client = TestClient(app)

    r_seed = client.post("/api/rag/seed")
    assert r_seed.status_code == 200
    assert r_seed.json()["created"] == 3

    r_list = client.get("/api/rag/items")
    assert r_list.status_code == 200
    assert len(r_list.json()["items"]) == 3

    r_search = client.post("/api/rag/search", json={"query": "pengingat obat malam"})
    assert r_search.status_code == 200
    matches = r_search.json()["matches"]
    assert len(matches) >= 1
    assert matches[0]["category"] == "obat"

    r_add = client.post(
        "/api/rag/items",
        json={
            "title": "Alergi Udang",
            "category": "catatan",
            "content": "Hindari udang dan kerang saat makan di luar.",
        },
    )
    assert r_add.status_code == 200
    new_id = r_add.json()["id"]

    r_del = client.delete(f"/api/rag/items/{new_id}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True


def test_voice_cleaner_and_voices_endpoint(tmp_path: Path) -> None:
    from opensira.voice.tts import clean_text_for_speech

    cleaned = clean_text_for_speech("**Jadwal obat**: minum `Vitamin D` pukul 07:30 https://example.com")
    assert "**" not in cleaned
    assert "https://" not in cleaned
    assert "Vitamin D" in cleaned

    cfg = OpenSiraConfig(
        engine=EngineConfig(provider="gemini", model="gemini-2.5-flash"),
        agent=AgentConfig(workspace_dir=str(tmp_path)),
        data_dir=str(tmp_path),
    )
    db_file = tmp_path / "voice_test.db"
    app = create_app(
        config=cfg,
        store=LocalStore(db_file),
        rag_store=PersonalRAGStore(db_file),
    )
    client = TestClient(app)

    r_voices = client.get("/api/voice/voices")
    assert r_voices.status_code == 200
    body = r_voices.json()
    assert body["default_voice"] == "id-ID-GadisNeural"
    assert len(body["voices"]) == 1
    assert body["voices"][0]["id"] == "id-ID-GadisNeural"

