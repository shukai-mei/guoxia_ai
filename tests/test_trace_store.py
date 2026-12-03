from datetime import datetime, timedelta

from guoxia_ai.trace.store import TraceStore


def _payload(trace_id="t1", session_id="s1", turn=1, created_at="2026-12-01 10:00:00",
             loop_rounds=2):
    return {
        "trace_id": trace_id,
        "session_id": session_id,
        "turn_index": turn,
        "created_at": created_at,
        "path_used": "synthesize",
        "nodes": [],
        "summary": {
            "loop_rounds": loop_rounds,
            "tool_errors": [],
            "budget_relaxed": False,
            "total_tokens": {"input_tokens": 100, "output_tokens": 50},
            "elapsed_ms": 1200.5,
        },
    }


async def test_insert_and_get_trace_roundtrip(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    await store.insert(_payload())
    trace = await store.get_trace("t1")
    assert trace["trace_id"] == "t1"
    assert trace["session_id"] == "s1"
    assert trace["summary"]["loop_rounds"] == 2


async def test_get_trace_missing_returns_none(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    assert await store.get_trace("nope") is None


async def test_list_session_traces_ordered_by_turn(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    await store.insert(_payload("t2", "s1", turn=2, created_at="2026-12-01 10:05:00"))
    await store.insert(_payload("t1", "s1", turn=1, created_at="2026-12-01 10:00:00"))
    await store.insert(_payload("t3", "s2", turn=1))
    items = await store.list_session_traces("s1")
    assert [i["trace_id"] for i in items] == ["t1", "t2"]
    summary = items[0]
    assert summary["turn_index"] == 1
    assert summary["path_used"] == "synthesize"
    assert summary["loop_rounds"] == 2
    assert summary["total_tokens"] == {"input_tokens": 100, "output_tokens": 50}
    assert summary["elapsed_ms"] == 1200.5


async def test_delete_for_sessions(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    await store.insert(_payload("t1", "s1"))
    await store.insert(_payload("t2", "s2"))
    await store.insert(_payload("t3", "s2", turn=2))
    removed = await store.delete_for_sessions(["s1"])
    assert removed == 1
    assert await store.get_trace("t1") is None
    assert await store.get_trace("t2") is not None
    assert await store.delete_for_sessions(["s2"]) == 2
    assert await store.get_trace("t2") is None
    assert await store.delete_for_sessions([]) == 0


async def test_cleanup_orphans_removes_stale_without_live_session(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    now = datetime(2026, 12, 3, 12, 0, 0)
    await store.insert(_payload("old", "gone", created_at="2026-11-20 10:00:00"))
    await store.insert(_payload("fresh", "gone", created_at="2026-12-02 10:00:00"))
    await store.insert(_payload("alive", "live", created_at="2026-11-20 10:00:00"))
    removed = await store.cleanup_orphans(7, live_session_ids={"live"}, now=now)
    assert removed == 1
    assert await store.get_trace("old") is None
    assert await store.get_trace("fresh") is not None
    assert await store.get_trace("alive") is not None


async def test_cleanup_orphans_without_live_set_removes_all_stale(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    now = datetime(2026, 12, 3, 12, 0, 0)
    await store.insert(_payload("old", "s1", created_at="2026-11-20 10:00:00"))
    await store.insert(_payload("fresh", "s1", created_at="2026-12-02 10:00:00"))
    assert await store.cleanup_orphans(7, live_session_ids=None, now=now) == 1
    assert await store.get_trace("old") is None
    assert await store.get_trace("fresh") is not None


def _report(report_id="r1", created_at="2026-12-03 09:00:00", mode="mock"):
    return {
        "report_id": report_id,
        "created_at": created_at,
        "mode": mode,
        "levels": {
            "l1": {"passed": 9, "total": 10, "pass_rate": 0.9},
            "l3": {"passed": 100, "total": 100, "pass_rate": 1.0},
        },
        "cases": [],
    }


async def test_report_insert_list_and_get(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    await store.insert_report(_report("r1", created_at="2026-12-03 09:00:00"))
    await store.insert_report(_report("r2", created_at="2026-12-03 10:00:00", mode="real"))
    reports = await store.list_reports()
    assert [r["report_id"] for r in reports] == ["r2", "r1"]
    assert reports[0]["mode"] == "real"
    assert reports[0]["levels"]["l3"]["pass_rate"] == 1.0
    detail = await store.get_report("r1")
    assert detail["levels"]["l1"]["total"] == 10
    assert await store.get_report("nope") is None


async def test_list_reports_respects_limit(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    for i in range(5):
        await store.insert_report(_report(f"r{i}", created_at=f"2026-12-03 09:0{i}:00"))
    assert len(await store.list_reports(limit=3)) == 3
