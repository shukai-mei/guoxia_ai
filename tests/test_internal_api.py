"""内部查询 API：鉴权（fail-closed）、trace 查询、会话轮次列表、评测报告列表/详情。"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from guoxia_ai.agent.graph import GraphBundle
from guoxia_ai.agent.memory import SessionStore
from guoxia_ai.config import settings
from guoxia_ai.routes import internal as internal_routes
from guoxia_ai.trace.store import TraceStore

TOKEN = "test-internal-token"


@pytest.fixture(autouse=True)
def _restore_token():
    original = settings.center_internal_token
    yield
    object.__setattr__(settings, "center_internal_token", original)


def _payload(trace_id="t1", session_id="s1", turn=1):
    return {
        "trace_id": trace_id,
        "session_id": session_id,
        "turn_index": turn,
        "created_at": "2026-12-01 10:00:00",
        "path_used": "synthesize",
        "nodes": [
            {"name": "guard_input", "started_at": "2026-12-01 10:00:00",
             "elapsed_ms": 1.0, "children": []}
        ],
        "summary": {"loop_rounds": 1, "tool_errors": [], "budget_relaxed": False,
                    "total_tokens": None, "elapsed_ms": 100.0},
    }


def _report(report_id="r1"):
    return {
        "report_id": report_id,
        "created_at": "2026-12-03 09:00:00",
        "mode": "mock",
        "levels": {"l3": {"passed": 100, "total": 100, "pass_rate": 1.0}},
        "cases": [],
    }


async def _make_app(tmp_path, session_ids=None):
    # settings 为 frozen dataclass：测试期用 object.__setattr__ 注入内部令牌
    object.__setattr__(settings, "center_internal_token", TOKEN)
    app = FastAPI()
    session_store = SessionStore(tmp_path / "app.db")
    trace_store = TraceStore(tmp_path / "traces.db")
    for session_id in session_ids or []:
        await session_store.touch(session_id)
    bundle = GraphBundle(session_store=session_store, trace_store=trace_store)
    app.state.bundle = bundle
    app.include_router(internal_routes.router, prefix="/api/internal")
    return app, trace_store


def _headers():
    return {"X-Internal-Token": TOKEN}


async def test_requires_token_and_fails_closed(tmp_path):
    app, _ = await _make_app(tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/internal/traces/t1").status_code == 401
        assert client.get("/api/internal/traces/t1", headers={"X-Internal-Token": "bad"}).status_code == 401


async def test_trace_query_200_and_404(tmp_path):
    app, trace_store = await _make_app(tmp_path, session_ids=["s1"])
    await trace_store.insert(_payload())
    with TestClient(app) as client:
        resp = client.get("/api/internal/traces/t1", headers=_headers())
        assert resp.status_code == 200
        body = resp.json()
        assert body["trace_id"] == "t1"
        assert body["nodes"][0]["name"] == "guard_input"
        assert client.get("/api/internal/traces/nope", headers=_headers()).status_code == 404


async def test_session_traces_list(tmp_path):
    app, trace_store = await _make_app(tmp_path, session_ids=["s1"])
    await trace_store.insert(_payload("t2", "s1", turn=2))
    await trace_store.insert(_payload("t1", "s1", turn=1))
    with TestClient(app) as client:
        resp = client.get("/api/internal/sessions/s1/traces", headers=_headers())
        assert resp.status_code == 200
        body = resp.json()
        assert body["session_id"] == "s1"
        assert [t["trace_id"] for t in body["traces"]] == ["t1", "t2"]
        assert body["traces"][0]["loop_rounds"] == 1
        # 会话不存在 → 404
        assert client.get("/api/internal/sessions/unknown/traces", headers=_headers()).status_code == 404


async def test_evals_list_and_detail(tmp_path):
    app, trace_store = await _make_app(tmp_path)
    await trace_store.insert_report(_report())
    with TestClient(app) as client:
        resp = client.get("/api/internal/evals", headers=_headers())
        assert resp.status_code == 200
        reports = resp.json()["reports"]
        assert len(reports) == 1
        assert reports[0]["report_id"] == "r1"
        assert reports[0]["levels"]["l3"]["pass_rate"] == 1.0

        resp = client.get("/api/internal/evals/r1", headers=_headers())
        assert resp.status_code == 200
        assert resp.json()["mode"] == "mock"
        assert client.get("/api/internal/evals/nope", headers=_headers()).status_code == 404
