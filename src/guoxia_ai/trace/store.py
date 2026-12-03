"""链路与评测报告持久化：独立 traces.db（与 app.db 分离，可单独清理归档）。

traces 表一行一链路（payload 为整轮 JSON），写完即查、无更新；reports 表
存评测报告快照供内部 API 查询。与 QueryLogger 同用 sqlite3 同步驱动，
写库经 asyncio.to_thread 由调用方执行，失败仅告警。
"""

import asyncio
import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traces_session ON traces (session_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces (created_at);
CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reports_created ON reports (created_at);
"""

_SQL_VAR_BATCH = 500


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class TraceStore:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.executescript(SCHEMA)
        return conn

    async def insert(self, payload: dict) -> None:
        await asyncio.to_thread(self._insert, payload)

    def _insert(self, payload: dict) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO traces "
                "(trace_id, session_id, turn_index, created_at, payload) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    payload["trace_id"],
                    payload["session_id"],
                    payload.get("turn_index") or 0,
                    payload.get("created_at") or _now(),
                    json.dumps(payload, ensure_ascii=False),
                ),
            )

    async def get_trace(self, trace_id: str) -> dict | None:
        return await asyncio.to_thread(self._get_trace, trace_id)

    def _get_trace(self, trace_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM traces WHERE trace_id = ?", (trace_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    async def list_session_traces(self, session_id: str) -> list[dict]:
        return await asyncio.to_thread(self._list_session_traces, session_id)

    def _list_session_traces(self, session_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload FROM traces WHERE session_id = ? "
                "ORDER BY turn_index, created_at",
                (session_id,),
            ).fetchall()
        items = []
        for (payload_text,) in rows:
            payload = json.loads(payload_text)
            summary = payload.get("summary") or {}
            items.append(
                {
                    "trace_id": payload.get("trace_id"),
                    "turn_index": payload.get("turn_index"),
                    "created_at": payload.get("created_at"),
                    "path_used": payload.get("path_used"),
                    "loop_rounds": summary.get("loop_rounds"),
                    "total_tokens": summary.get("total_tokens"),
                    "elapsed_ms": summary.get("elapsed_ms"),
                }
            )
        return items

    async def delete_for_sessions(self, session_ids: list[str]) -> int:
        return await asyncio.to_thread(self._delete_for_sessions, session_ids)

    def _delete_for_sessions(self, session_ids: list[str]) -> int:
        if not session_ids:
            return 0
        removed = 0
        with self._connect() as conn:
            for start in range(0, len(session_ids), _SQL_VAR_BATCH):
                batch = session_ids[start : start + _SQL_VAR_BATCH]
                placeholders = ",".join("?" for _ in batch)
                cursor = conn.execute(
                    f"DELETE FROM traces WHERE session_id IN ({placeholders})", batch
                )
                removed += cursor.rowcount
        return removed

    async def cleanup_orphans(
        self,
        max_age_days: int,
        live_session_ids: set[str] | None = None,
        now: datetime | None = None,
    ) -> int:
        """按 created_at 超龄清理孤儿链路：会话已不存在的超龄 trace 一并删除。"""
        return await asyncio.to_thread(
            self._cleanup_orphans, max_age_days, live_session_ids, now
        )

    def _cleanup_orphans(
        self, max_age_days: int, live_session_ids: set[str] | None, now: datetime | None
    ) -> int:
        now = now or datetime.now()
        cutoff = (now - timedelta(days=max_age_days)).strftime("%Y-%m-%d %H:%M:%S")
        removed = 0
        with self._connect() as conn:
            if not live_session_ids:
                removed = conn.execute(
                    "DELETE FROM traces WHERE created_at < ?", (cutoff,)
                ).rowcount
            else:
                live = list(live_session_ids)
                for start in range(0, len(live), _SQL_VAR_BATCH):
                    batch = live[start : start + _SQL_VAR_BATCH]
                    placeholders = ",".join("?" for _ in batch)
                    cursor = conn.execute(
                        f"DELETE FROM traces WHERE created_at < ? "
                        f"AND session_id NOT IN ({placeholders})",
                        [cutoff, *batch],
                    )
                    removed += cursor.rowcount
        return removed

    async def insert_report(self, payload: dict) -> None:
        await asyncio.to_thread(self._insert_report, payload)

    def _insert_report(self, payload: dict) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO reports (report_id, created_at, payload) "
                "VALUES (?, ?, ?)",
                (
                    payload["report_id"],
                    payload.get("created_at") or _now(),
                    json.dumps(payload, ensure_ascii=False),
                ),
            )

    async def list_reports(self, limit: int = 20) -> list[dict]:
        return await asyncio.to_thread(self._list_reports, limit)

    def _list_reports(self, limit: int) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload FROM reports ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        items = []
        for (payload_text,) in rows:
            payload = json.loads(payload_text)
            levels = payload.get("levels") or {}
            items.append(
                {
                    "report_id": payload.get("report_id"),
                    "created_at": payload.get("created_at"),
                    "mode": payload.get("mode"),
                    "levels": {
                        name: {
                            "passed": level.get("passed"),
                            "total": level.get("total"),
                            "pass_rate": level.get("pass_rate"),
                        }
                        for name, level in levels.items()
                    },
                }
            )
        return items

    async def get_report(self, report_id: str) -> dict | None:
        return await asyncio.to_thread(self._get_report, report_id)

    def _get_report(self, report_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM reports WHERE report_id = ?", (report_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None
