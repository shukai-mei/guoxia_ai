"""多轮记忆支撑：会话元数据与语义缓存（SQLite）、超窗摘要压缩、指代检测。

- 会话原始消息由 langgraph checkpointer 持久化；session_meta 记录轮数与活跃时间。
- 压缩：历史超过 token 预算时，最早消息合并为"只留事实"的结构化摘要，模型只看到
  摘要 + 最近窗口；工具结果（query_result/retrieved_docs）从不进入模型上下文。
- 语义缓存只服务独立完整提问；含指代的问题跳过缓存走完整链路。
"""

import asyncio
import json
import logging
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS session_meta (
    thread_id TEXT PRIMARY KEY,
    message_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS semantic_cache (
    question_norm TEXT PRIMARY KEY,
    answer TEXT NOT NULL,
    sources TEXT NOT NULL,
    hits INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
"""

ANAPHORA_MARKERS = ("那", "呢", "它", "这", "换", "再", "刚", "也", "前面", "刚才", "上一")

SUMMARY_SYSTEM_PROMPT = (
    "你是对话摘要器。把以下对话压缩成简短的结构化摘要，只保留事实性信息"
    "（用户问过什么、得到过哪些结论与条件），去掉寒暄与冗余。直接输出摘要文本。"
)


def is_anaphoric(text: str) -> bool:
    """启发式指代检测：命中常见指代词则视为依赖上文，跳过语义缓存。"""
    return any(marker in text for marker in ANAPHORA_MARKERS)


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


class SessionStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(SCHEMA)

    async def touch(self, thread_id: str) -> int:
        """记录一轮活动并返回累计轮数（human 消息计数）。"""
        return await asyncio.to_thread(self._touch, thread_id)

    def _touch(self, thread_id: str) -> int:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO session_meta (thread_id, message_count, updated_at) "
                "VALUES (?, 1, ?) "
                "ON CONFLICT(thread_id) DO UPDATE SET "
                "message_count = message_count + 1, updated_at = excluded.updated_at",
                (thread_id, now),
            )
            row = conn.execute(
                "SELECT message_count FROM session_meta WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        return row[0] if row else 0

    def get_meta(self, thread_id: str) -> dict | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT message_count, updated_at FROM session_meta WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if row is None:
            return None
        return {"message_count": row[0], "updated_at": row[1]}

    async def delete(self, thread_id: str) -> None:
        await asyncio.to_thread(self._delete, thread_id)

    def _delete(self, thread_id: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM session_meta WHERE thread_id = ?", (thread_id,))

    async def cleanup(self, max_age_days: int = 7, now: datetime | None = None) -> int:
        """清理超过 max_age_days 无活动的会话元数据，返回清理条数。"""
        stale = await asyncio.to_thread(self._stale_ids, max_age_days, now)
        if not stale:
            return 0
        await asyncio.to_thread(self._delete_many, stale)
        return len(stale)

    def stale_thread_ids(self, max_age_days: int = 7, now: datetime | None = None) -> list[str]:
        """返回超过 max_age_days 无活动的会话 id（供链路联动清理使用）。"""
        return self._stale_ids(max_age_days, now)

    def thread_ids(self) -> list[str]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT thread_id FROM session_meta").fetchall()
        return [row[0] for row in rows]

    @staticmethod
    def _cutoff(max_age_days: int, now: datetime | None) -> str:
        now = now or datetime.now()
        return (now - timedelta(days=max_age_days)).strftime("%Y-%m-%d %H:%M:%S")

    def _stale_ids(self, max_age_days: int, now: datetime | None) -> list[str]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT thread_id FROM session_meta WHERE updated_at < ?",
                (self._cutoff(max_age_days, now),),
            ).fetchall()
        return [row[0] for row in rows]

    def _delete_many(self, thread_ids: list[str]) -> None:
        with sqlite3.connect(self.db_path) as conn:
            for start in range(0, len(thread_ids), 500):
                batch = thread_ids[start : start + 500]
                placeholders = ",".join("?" for _ in batch)
                conn.execute(
                    f"DELETE FROM session_meta WHERE thread_id IN ({placeholders})", batch
                )

    async def cache_get(self, question_norm: str) -> dict | None:
        return await asyncio.to_thread(self._cache_get, question_norm)

    def _cache_get(self, question_norm: str) -> dict | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT answer, sources FROM semantic_cache WHERE question_norm = ?",
                (question_norm,),
            ).fetchone()
        if row is None:
            return None
        try:
            sources = json.loads(row[1])
        except json.JSONDecodeError:
            sources = []
        return {"answer": row[0], "sources": sources}

    async def cache_put(self, question_norm: str, answer: str, sources: list) -> None:
        await asyncio.to_thread(self._cache_put, question_norm, answer, sources)

    def _cache_put(self, question_norm: str, answer: str, sources: list) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO semantic_cache (question_norm, answer, sources, hits, created_at) "
                "VALUES (?, ?, ?, 1, ?) "
                "ON CONFLICT(question_norm) DO UPDATE SET hits = hits + 1",
                (question_norm, answer, json.dumps(sources, ensure_ascii=False), now),
            )


class MemoryManager:
    """超窗摘要压缩：历史超出预算时压缩最早消息，模型上下文 = 摘要 + 最近窗口。"""

    def __init__(self, model, token_budget: int = 2000, recent_rounds: int = 10):
        self.model = model
        self.token_budget = token_budget
        self.recent_rounds = recent_rounds

    async def compact(self, messages: list) -> list[dict]:
        """返回供模型使用的上下文消息 [{role, content}]，总量不超预算。"""
        pairs = _as_pairs(messages)
        window = self.recent_rounds * 2  # 每轮 = 用户 + 助手两条
        if self._tokens(pairs) <= self.token_budget or len(pairs) <= window:
            return [{"role": role, "content": content} for role, content in pairs]
        keep = pairs[-window:]
        old = pairs[:-window]
        summary = await asyncio.to_thread(self._summarize, old)
        compacted = [{"role": "assistant", "content": f"此前对话摘要：{summary}"}] + [
            {"role": role, "content": content} for role, content in keep
        ]
        if self._tokens([(m["role"], m["content"]) for m in compacted]) > self.token_budget:
            # 摘要后仍超预算：仅保留摘要与最近一轮，摘要按剩余预算截断
            keep_last = pairs[-2:]
            room = self.token_budget - self._tokens(keep_last)
            summary = summary[: max(room * 2, 50)]
            compacted = [{"role": "assistant", "content": f"此前对话摘要：{summary}"}] + [
                {"role": role, "content": content} for role, content in keep_last
            ]
        return compacted

    def _summarize(self, pairs: list[tuple[str, str]]) -> str:
        transcript = "\n".join(f"{role}: {content}" for role, content in pairs)
        response = self.model.invoke(
            [("system", SUMMARY_SYSTEM_PROMPT), ("user", transcript)]
        )
        content = response.content
        if isinstance(content, str):
            return content.strip()
        return "".join(str(part) for part in content).strip()

    @staticmethod
    def _tokens(pairs: list[tuple[str, str]]) -> int:
        from .guardrails import estimate_tokens

        return sum(estimate_tokens(content) for _, content in pairs)


def _as_pairs(messages: list) -> list[tuple[str, str]]:
    pairs = []
    for msg in messages:
        if isinstance(msg, dict):
            role, content = msg.get("type") or msg.get("role"), msg.get("content")
        else:
            role, content = getattr(msg, "type", ""), getattr(msg, "content", "")
        if role in ("human", "ai", "assistant", "user") and isinstance(content, str) and content:
            pairs.append(("user" if role in ("human", "user") else "assistant", content))
    return pairs
