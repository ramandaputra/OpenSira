"""Local-first SQLite store for sessions, conversation messages, and agent execution traces."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalStore:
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
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_calls_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS traces (
                    id TEXT PRIMARY KEY,
                    session_id TEXT,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    steps_count INTEGER NOT NULL,
                    tool_calls_count INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT,
                    steps_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    # ---- Sessions ----

    def create_session(
        self,
        title: str,
        provider: str,
        model: str,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        sid = session_id or uuid.uuid4().hex[:12]
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, title, provider, model, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, title, provider, model, now, now),
            )
        return {
            "id": sid,
            "title": title,
            "provider": provider,
            "model": model,
            "created_at": now,
            "updated_at": now,
        }

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    def touch_session(
        self, session_id: str, title: str | None = None, provider: str | None = None, model: str | None = None
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            if title is not None:
                conn.execute(
                    "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                    (title, now, session_id),
                )
            elif provider is not None and model is not None:
                conn.execute(
                    "UPDATE sessions SET provider = ?, model = ?, updated_at = ? WHERE id = ?",
                    (provider, model, now, session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id = ?",
                    (now, session_id),
                )

    # ---- Messages ----

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        mid = uuid.uuid4().hex[:12]
        now = _utc_now()
        tc_json = json.dumps(tool_calls) if tool_calls else None
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, session_id, role, content, tool_calls_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (mid, session_id, role, content, tc_json, now),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
        return {
            "id": mid,
            "session_id": session_id,
            "role": role,
            "content": content,
            "tool_calls": tool_calls or [],
            "created_at": now,
        }

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            raw_tc = d.pop("tool_calls_json", None)
            d["tool_calls"] = json.loads(raw_tc) if raw_tc else []
            out.append(d)
        return out

    # ---- Execution Traces ----

    def record_trace(
        self,
        session_id: str | None,
        provider: str,
        model: str,
        steps: list[dict[str, Any]],
        tool_calls_count: int,
        prompt_tokens: int,
        completion_tokens: int,
        total_latency_ms: float,
        status: str,
        error: str | None = None,
    ) -> dict[str, Any]:
        tid = uuid.uuid4().hex[:12]
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO traces (
                    id, session_id, provider, model, steps_count, tool_calls_count,
                    prompt_tokens, completion_tokens, total_latency_ms,
                    status, error, steps_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    session_id,
                    provider,
                    model,
                    len(steps),
                    tool_calls_count,
                    prompt_tokens,
                    completion_tokens,
                    round(total_latency_ms, 2),
                    status,
                    error,
                    json.dumps(steps),
                    now,
                ),
            )
        return {
            "id": tid,
            "session_id": session_id,
            "provider": provider,
            "model": model,
            "steps_count": len(steps),
            "tool_calls_count": tool_calls_count,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_latency_ms": round(total_latency_ms, 2),
            "status": status,
            "error": error,
            "steps": steps,
            "created_at": now,
        }

    def list_traces(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["steps"] = json.loads(d.pop("steps_json"))
            out.append(d)
        return out
