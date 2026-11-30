"""查询日志闭环：全量落库（问题/意图/SQL/校验结果/执行结果/路径）与模板晋升标记。

晋升：同形态（字面量归一）自由 SQL 累计达到阈值且校验+执行通过率达标时，
在 template_candidates 表打标，供离线分析决定升格为参数化模板。
"""

import asyncio
import json
import logging
import re
import sqlite3
from pathlib import Path

from sqlglot import exp, parse_one

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS query_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    question TEXT NOT NULL,
    intent TEXT,
    path TEXT NOT NULL,
    sql TEXT,
    validation_ok INTEGER,
    execution_ok INTEGER,
    result_count INTEGER,
    latency_ms INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS template_candidates (
    sql_shape TEXT PRIMARY KEY,
    total INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    marked_at TEXT NOT NULL
);
"""


def sql_shape(sql: str) -> str:
    """字面量归一化后的 SQL 形态（'xx'、123 → ?），用于识别同形态查询。"""
    try:
        expr = parse_one(sql, read="mysql")
        for node in list(expr.walk()):
            if isinstance(node, exp.Literal):
                node.replace(exp.Placeholder())
        return expr.sql(dialect="mysql").strip()
    except Exception:
        return re.sub(r"'[^']*'|\d+", "?", sql).strip()


class QueryLogger:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.executescript(SCHEMA)
        return conn

    async def log(
        self,
        session_id: str,
        question: str,
        path: str,
        intent: str | None = None,
        sql: str | None = None,
        validation_ok: bool | None = None,
        execution_ok: bool | None = None,
        result_count: int = 0,
        latency_ms: int = 0,
    ) -> None:
        await asyncio.to_thread(
            self._insert,
            session_id, question, intent, path, sql,
            validation_ok, execution_ok, result_count, latency_ms,
        )

    def _insert(self, *args) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO query_log (session_id, question, intent, path, sql, "
                "validation_ok, execution_ok, result_count, latency_ms, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now', 'localtime'))",
                args,
            )

    async def maybe_promote(self, threshold_count: int, threshold_pass_rate: float) -> list[str]:
        """返回本轮新标记为模板候选的 SQL 形态列表。"""
        return await asyncio.to_thread(self._promote, threshold_count, threshold_pass_rate)

    def _promote(self, threshold_count: int, threshold_pass_rate: float) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT sql, validation_ok, execution_ok FROM query_log "
                "WHERE path = 'free_sql' AND sql IS NOT NULL"
            ).fetchall()
        buckets: dict[str, list[int]] = {}
        for sql, validation_ok, execution_ok in rows:
            buckets.setdefault(sql_shape(sql), []).append(1 if validation_ok and execution_ok else 0)
        marked: list[str] = []
        for shape, results in buckets.items():
            total, passed = len(results), sum(results)
            if total < threshold_count or passed / total < threshold_pass_rate:
                continue
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO template_candidates (sql_shape, total, passed, marked_at) "
                    "VALUES (?, ?, ?, datetime('now', 'localtime')) "
                    "ON CONFLICT(sql_shape) DO UPDATE SET total=excluded.total, "
                    "passed=excluded.passed, marked_at=excluded.marked_at",
                    (shape, total, passed),
                )
            marked.append(shape)
        return marked

    def candidates(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT sql_shape, total, passed, marked_at FROM template_candidates").fetchall()
        return [{"sql_shape": r[0], "total": r[1], "passed": r[2], "marked_at": r[3]} for r in rows]

    def recent_free_sql_shots(self, limit: int = 2) -> list[dict]:
        """取最近校验通过的自由 SQL 作为动态 few-shot。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT question, sql FROM query_log WHERE path = 'free_sql' "
                "AND validation_ok = 1 AND execution_ok = 1 AND result_count > 0 "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"question": r[0], "sql": r[1]} for r in rows]
