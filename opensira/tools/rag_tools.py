"""Built-in Personal RAG tools allowing the agent to search and save personal reminders/schedules."""

from __future__ import annotations

from typing import Any

from opensira.memory.rag import PersonalRAGStore, fetch_gemini_embedding
from opensira.tools.base import Tool, ToolResult


class SearchPersonalRAGTool(Tool):
    name = "search_personal_rag"
    category = "personal_rag"
    description = (
        "Search the user's local Personal RAG store for personal schedules, meal reminders, "
        "medication schedules, and personal notes."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query describing the personal info needed.",
            },
            "top_k": {
                "type": "integer",
                "description": "Max items to return (default 5).",
            },
        },
        "required": ["query"],
    }

    def __init__(self, rag_store: PersonalRAGStore, gemini_api_key: str | None = None) -> None:
        self.rag_store = rag_store
        self.gemini_api_key = gemini_api_key

    async def execute(self, query: str, top_k: int = 5) -> ToolResult:
        emb = await fetch_gemini_embedding(query, self.gemini_api_key)
        matches = self.rag_store.search(query=query, top_k=max(1, min(int(top_k), 10)), query_embedding=emb)
        if not matches:
            return ToolResult(ok=True, output="Tidak ada catatan Personal RAG yang cocok.")
        lines = []
        for m in matches:
            sched = f" (Waktu: {m['schedule_time']})" if m.get("schedule_time") else ""
            lines.append(f"- [{m['category']}] {m['title']}{sched}: {m['content']}")
        return ToolResult(ok=True, output="\n".join(lines))


class SavePersonalReminderTool(Tool):
    name = "save_personal_reminder"
    category = "personal_rag"
    description = (
        "Save a new personal reminder, meal schedule, medication schedule, or personal note "
        "into the user's local Personal RAG database."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Short title, e.g. 'Jadwal Minum Vitamin D' or 'Jadwal Makan Siang'.",
            },
            "category": {
                "type": "string",
                "description": "Category: 'jadwal_makan', 'obat', 'jadwal', or 'catatan'.",
            },
            "content": {
                "type": "string",
                "description": "Full details of the schedule, dosage, or personal note.",
            },
            "schedule_time": {
                "type": "string",
                "description": "Optional time/schedule string, e.g. '07:30' or 'Setiap hari 20:00'.",
            },
            "tags": {
                "type": "string",
                "description": "Optional comma-separated keywords.",
            },
        },
        "required": ["title", "category", "content"],
    }

    def __init__(self, rag_store: PersonalRAGStore, gemini_api_key: str | None = None) -> None:
        self.rag_store = rag_store
        self.gemini_api_key = gemini_api_key

    async def execute(
        self,
        title: str,
        category: str,
        content: str,
        schedule_time: str = "",
        tags: str = "",
    ) -> ToolResult:
        emb = await fetch_gemini_embedding(f"{title} {category} {schedule_time} {content}", self.gemini_api_key)
        item = self.rag_store.add_item(
            title=title,
            category=category,
            content=content,
            schedule_time=schedule_time,
            tags=tags,
            embedding=emb,
        )
        return ToolResult(
            ok=True,
            output=f"Tersimpan di Personal RAG (id={item['id']}): [{item['category']}] {item['title']} {item['schedule_time']}".strip(),
        )
