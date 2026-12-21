"""Smart Query Router: routes general queries to Gemini AI and personal queries to Personal RAG + Gemini."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from opensira.memory.rag import PersonalRAGStore, fetch_gemini_embedding

_PERSONAL_PATTERNS = [
    re.compile(r"\b(jadwal\s+makan|sarapan|makan\s+siang|makan\s+malam)\b", re.IGNORECASE),
    re.compile(r"\b(minum\s+obat|makan\s+obat|obat\s+saya|vitamin\s+saya|dosis\s+obat|obat)\b", re.IGNORECASE),
    re.compile(r"\b(pengingat|ingatkan|reminder|alarm|rutinitas|agenda)\b", re.IGNORECASE),
    re.compile(r"\b(catatan\s+saya|catatan\s+pribadi|jadwal\s+saya|profil\s+saya|alergi\s+saya|pantangan\s+saya)\b", re.IGNORECASE),
    re.compile(r"\b(my\s+schedule|my\s+meal|my\s+medicine|my\s+medication|my\s+reminder|my\s+notes)\b", re.IGNORECASE),
    re.compile(r"\b(jam\s+berapa\s+(saya|aku)\s+(makan|minum|tidur|olahraga|obat))\b", re.IGNORECASE),
]


class RouteDecision(BaseModel):
    source: Literal["rag", "gemini"]
    reason: str
    rag_matches: list[dict[str, Any]] = Field(default_factory=list)
    augmented_system_prompt: str


class QueryRouter:
    """Classifies each query into Personal RAG vs General Gemini AI and builds grounded context."""

    def __init__(self, rag_store: PersonalRAGStore, gemini_api_key: str | None = None) -> None:
        self.rag_store = rag_store
        self.gemini_api_key = gemini_api_key

    @staticmethod
    def has_personal_intent(query: str) -> bool:
        return any(p.search(query) for p in _PERSONAL_PATTERNS)

    async def route(self, query: str, base_system_prompt: str, top_k: int = 4) -> RouteDecision:
        personal_intent = self.has_personal_intent(query)

        query_emb: list[float] | None = None
        if self.rag_store.count() > 0 and self.gemini_api_key:
            query_emb = await fetch_gemini_embedding(query, self.gemini_api_key)

        matches = self.rag_store.search(
            query=query,
            top_k=top_k,
            query_embedding=query_emb,
            min_score=0.08 if personal_intent else 0.45,
        )

        if personal_intent or matches:
            context_block = self._format_rag_context(matches)
            rag_instruction = (
                f"{base_system_prompt}\n\n"
                "=== MODE: PERSONAL RAG ===\n"
                "Pertanyaan pengguna berkaitan dengan data pribadi (jadwal makan, pengingat obat, rutinitas, atau catatan pribadi).\n"
                "Gunakan konteks Personal RAG berikut sebagai sumber utama jawaban Anda.\n"
                "Jika pengguna meminta menyimpan pengingat/jadwal baru, panggil tool `save_personal_reminder`.\n"
                "Jika data yang ditanyakan tidak ada di konteks Personal RAG di bawah, katakan dengan jujur bahwa catatan tersebut belum tersimpan dan tawarkan untuk menyimpannya.\n\n"
                f"{context_block}"
            )
            reason = (
                f"Terdeteksi pertanyaan pribadi dengan {len(matches)} catatan RAG relevan."
                if personal_intent
                else f"Ditemukan {len(matches)} catatan Personal RAG dengan kecocokan tinggi."
            )
            return RouteDecision(
                source="rag",
                reason=reason,
                rag_matches=matches,
                augmented_system_prompt=rag_instruction,
            )

        general_instruction = (
            f"{base_system_prompt}\n\n"
            "=== MODE: GENERAL GEMINI AI ===\n"
            "Ini adalah pertanyaan umum. Jawab secara jelas, akurat, dan ringkas menggunakan pengetahuan umum Anda."
        )
        return RouteDecision(
            source="gemini",
            reason="Pertanyaan umum — dijawab langsung oleh Gemini AI.",
            rag_matches=[],
            augmented_system_prompt=general_instruction,
        )

    @staticmethod
    def _format_rag_context(matches: list[dict[str, Any]]) -> str:
        if not matches:
            return "[PERSONAL RAG CONTEXT: Belum ada catatan pribadi yang cocok di database lokal.]"
        lines = ["[PERSONAL RAG CONTEXT]"]
        for idx, m in enumerate(matches, start=1):
            sched = f" | Waktu: {m['schedule_time']}" if m.get("schedule_time") else ""
            lines.append(
                f"{idx}. [{m['category']}] {m['title']}{sched} (skor: {m['score']})\n"
                f"   Detail: {m['content']}"
            )
        return "\n".join(lines)
