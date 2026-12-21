"""Local-first Personal RAG store (SQLite) for schedules, meal/medicine reminders, and personal notes."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "ini", "itu",
    "apa", "kapan", "berapa", "jam", "saya", "aku", "ku", "tolong", "cek",
    "lihat", "tampilkan", "kasih", "tahu", "dong", "ya", "the", "is", "are",
    "what", "when", "my", "me", "for", "to", "of", "in", "on", "a", "an",
}

_SYNONYM_GROUPS: list[set[str]] = [
    {"makan", "sarapan", "makan siang", "makan malam", "meal", "diet", "nutrisi", "makanan"},
    {"obat", "minum obat", "vitamin", "suplemen", "resep", "dosis", "pil", "kapsul", "medicine"},
    {"pengingat", "reminder", "ingat", "ingatkan", "alarm", "jadwal", "rutinitas", "agenda"},
    {"tidur", "istirahat", "bangun", "olahraga", "senam", "jalan"},
]


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


def _expand_tokens(tokens: list[str]) -> set[str]:
    expanded = set(tokens)
    for tok in tokens:
        for group in _SYNONYM_GROUPS:
            if tok in group:
                expanded.update(w for w in group if " " not in w)
    return expanded


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


async def fetch_gemini_embedding(text: str, api_key: str | None) -> list[float] | None:
    """Compute semantic embedding via Gemini API when GEMINI_API_KEY is available."""
    if not api_key or not text.strip():
        return None
    url = "https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:embedContent"
    payload = {"content": {"parts": [{"text": text[:4000]}]}}
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(url, params={"key": api_key}, json=payload)
            if resp.status_code >= 400:
                return None
            data = resp.json()
            values = data.get("embedding", {}).get("values")
            if isinstance(values, list) and values:
                return [float(v) for v in values]
    except Exception:
        return None
    return None


class PersonalRAGStore:
    """Stores personal knowledge items (meal schedules, medication reminders, notes) and retrieves top-K matches."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS rag_items (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    schedule_time TEXT NOT NULL DEFAULT '',
                    tags TEXT NOT NULL DEFAULT '',
                    embedding_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def add_item(
        self,
        title: str,
        category: str,
        content: str,
        schedule_time: str = "",
        tags: str = "",
        embedding: list[float] | None = None,
    ) -> dict[str, Any]:
        item_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        emb_json = json.dumps(embedding) if embedding else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rag_items (
                    id, title, category, content, schedule_time, tags, embedding_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    title.strip(),
                    category.strip() or "catatan",
                    content.strip(),
                    schedule_time.strip(),
                    tags.strip(),
                    emb_json,
                    now,
                    now,
                ),
            )
        return {
            "id": item_id,
            "title": title.strip(),
            "category": category.strip() or "catatan",
            "content": content.strip(),
            "schedule_time": schedule_time.strip(),
            "tags": tags.strip(),
            "has_embedding": bool(embedding),
            "created_at": now,
            "updated_at": now,
        }

    def list_items(self, category: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM rag_items WHERE category = ? ORDER BY updated_at DESC LIMIT ?",
                    (category, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM rag_items ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["has_embedding"] = bool(d.pop("embedding_json", None))
            out.append(d)
        return out

    def delete_item(self, item_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM rag_items WHERE id = ?", (item_id,))
            return cur.rowcount > 0

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM rag_items").fetchone()
            return int(row["cnt"]) if row else 0

    def search(
        self,
        query: str,
        top_k: int = 5,
        query_embedding: list[float] | None = None,
        min_score: float = 0.08,
    ) -> list[dict[str, Any]]:
        """Hybrid lexical + synonym + optional Gemini embedding cosine retrieval."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM rag_items").fetchall()

        if not rows:
            return []

        q_tokens = _tokenize(query)
        q_expanded = _expand_tokens(q_tokens)
        q_lower = query.lower()

        # Compute document frequency for lightweight IDF weighting
        doc_tokens_list: list[list[str]] = []
        df: Counter[str] = Counter()
        for r in rows:
            full_text = f"{r['title']} {r['category']} {r['schedule_time']} {r['tags']} {r['content']}"
            toks = _tokenize(full_text)
            doc_tokens_list.append(toks)
            for unique_t in set(toks):
                df[unique_t] += 1

        n_docs = len(rows)
        scored: list[tuple[float, dict[str, Any]]] = []

        for r, d_tokens in zip(rows, doc_tokens_list):
            d_set = set(d_tokens)
            d_expanded = _expand_tokens(d_tokens)
            full_lower = f"{r['title']} {r['category']} {r['schedule_time']} {r['tags']} {r['content']}".lower()

            # 1. Exact/IDF lexical overlap
            lexical_score = 0.0
            if q_tokens:
                matched_weight = 0.0
                total_weight = 0.0
                for qt in q_tokens:
                    idf = math.log((n_docs + 1) / (df[qt] + 1)) + 1.0
                    total_weight += idf
                    if qt in d_set:
                        matched_weight += idf
                    elif qt in d_expanded:
                        matched_weight += idf * 0.65
                if total_weight > 0:
                    lexical_score = matched_weight / total_weight

            # 2. Synonym overlap bonus
            syn_overlap = len(q_expanded & d_expanded)
            syn_score = min(1.0, syn_overlap / max(1, len(q_expanded))) if q_expanded else 0.0

            # 3. Direct phrase/category boost
            phrase_boost = 0.0
            if r["category"].lower().replace("_", " ") in q_lower:
                phrase_boost += 0.25
            if r["title"].lower() in q_lower:
                phrase_boost += 0.3

            # 4. Optional semantic vector similarity
            vec_score = 0.0
            raw_emb = r["embedding_json"]
            if query_embedding and raw_emb:
                try:
                    doc_emb = json.loads(raw_emb)
                    vec_score = max(0.0, _cosine_similarity(query_embedding, doc_emb))
                except Exception:
                    vec_score = 0.0

            if vec_score > 0:
                score = 0.50 * vec_score + 0.35 * lexical_score + 0.15 * syn_score + phrase_boost
            else:
                score = 0.70 * lexical_score + 0.30 * syn_score + phrase_boost

            score = round(min(1.0, score), 4)
            if score >= min_score:
                item = dict(r)
                item.pop("embedding_json", None)
                item["score"] = score
                scored.append((score, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def seed_examples(self) -> list[dict[str, Any]]:
        """Insert helpful starter personal schedule/reminder items (Indonesian)."""
        samples = [
            {
                "title": "Jadwal Makan Harian",
                "category": "jadwal_makan",
                "schedule_time": "07:00, 12:30, 19:00",
                "tags": "makan, sarapan, makan siang, makan malam",
                "content": "Sarapan pukul 07:00 (oatmeal/telur), Makan siang pukul 12:30 (nasi, protein, sayur), Makan malam pukul 19:00 (hindari makanan berat setelah jam 20:00).",
            },
            {
                "title": "Pengingat Obat & Vitamin Pagi",
                "category": "obat",
                "schedule_time": "07:30",
                "tags": "obat, vitamin, pagi, setelah sarapan",
                "content": "Minum Vitamin D3 1000 IU dan Vitamin C 500mg pukul 07:30 tepat setelah sarapan dengan air putih.",
            },
            {
                "title": "Pengingat Obat Malam",
                "category": "obat",
                "schedule_time": "20:00",
                "tags": "obat, malam, setelah makan malam",
                "content": "Minum obat resep malam pukul 20:00 (30 menit setelah makan malam). Jangan dikonsumsi bersamaan dengan kopi atau teh.",
            },
        ]
        created: list[dict[str, Any]] = []
        for s in samples:
            created.append(self.add_item(**s))
        return created
