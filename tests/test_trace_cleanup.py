"""清理联动：过期会话清理后其 traces 删除，孤儿超龄 trace 兜底清理。"""

import sqlite3
from datetime import datetime, timedelta

from fastapi import FastAPI

from guoxia_ai.agent.graph import GraphBundle
from guoxia_ai.agent.memory import SessionStore
from guoxia_ai.main import _cleanup_sessions, _cleanup_traces
from guoxia_ai.trace.store import TraceStore


async def _trace(store, trace_id, session_id, created_at):
    await store.insert(
        {
            "trace_id": trace_id,
            "session_id": session_id,
            "turn_index": 1,
            "created_at": created_at,
            "path_used": "synthesize",
            "nodes": [],
            "summary": {"loop_rounds": 1, "tool_errors": [], "budget_relaxed": False,
                        "total_tokens": None, "elapsed_ms": 10.0},
        }
    )


def _app(tmp_path) -> FastAPI:
    app = FastAPI()
    session_store = SessionStore(tmp_path / "app.db")
    trace_store = TraceStore(tmp_path / "traces.db")
    bundle = GraphBundle(session_store=session_store, trace_store=trace_store)
    app.state.bundle = bundle
    return app


async def test_stale_session_traces_removed_by_cleanup_job(tmp_path):
    app = _app(tmp_path)
    store = app.state.bundle.session_store
    traces = app.state.bundle.trace_store
    await store.touch("stale-session")
    await store.touch("live-session")
    # 测试内把 stale-session 的活动时间拨回 8 天前（clock 不可注入，直接改库）
    old = (datetime.now() - timedelta(days=8)).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(str(tmp_path / "app.db")) as conn:
        conn.execute(
            "UPDATE session_meta SET updated_at = ? WHERE thread_id = ?",
            (old, "stale-session"),
        )
    await _trace(traces, "t-stale", "stale-session", "2026-11-20 10:00:00")
    await _trace(traces, "t-live", "live-session", "2026-11-20 10:00:00")

    stale = await _cleanup_sessions(app)
    assert stale == ["stale-session"]
    assert store.get_meta("stale-session") is None
    assert store.get_meta("live-session") is not None
    await _cleanup_traces(app, stale)
    assert await traces.get_trace("t-stale") is None
    assert await traces.get_trace("t-live") is not None


async def test_orphan_trace_cleanup_by_age_and_live_set(tmp_path):
    app = _app(tmp_path)
    store = app.state.bundle.session_store
    traces = app.state.bundle.trace_store
    await store.touch("live-session")
    # 孤儿：会话已不存在且 trace 超龄 → 清理；未超龄孤儿保留
    await _trace(traces, "orphan-old", "deleted-session", "2026-11-20 10:00:00")
    await _trace(traces, "orphan-fresh", "deleted-session", "2026-12-02 10:00:00")
    await _trace(traces, "live-old", "live-session", "2026-11-20 10:00:00")

    live = set(store.thread_ids())
    now = datetime(2026, 12, 3, 12, 0, 0)
    removed = await traces.cleanup_orphans(7, live_session_ids=live, now=now)
    assert removed == 1
    assert await traces.get_trace("orphan-old") is None
    assert await traces.get_trace("orphan-fresh") is not None
    assert await traces.get_trace("live-old") is not None


async def test_cleanup_returns_zero_when_no_stale(tmp_path):
    app = _app(tmp_path)
    store = app.state.bundle.session_store
    await store.touch("fresh")
    assert await _cleanup_sessions(app) == []
    assert store.get_meta("fresh") is not None
