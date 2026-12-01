from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from guoxia_ai.agent.graph import GraphBundle, build_graph
from guoxia_ai.agent.memory import SessionStore
from guoxia_ai.routes import chat as chat_routes, sessions as session_routes


class _Router:
    def glossary_intent(self, message: str) -> dict | None:
        return None

    def route(self, message: str) -> dict:
        return {"intent": "property_query", "confidence": 0.9, "fallback": False}


class _Extractor:
    def extract(self, message: str, last_params: dict) -> dict:
        return {}


class _Executor:
    async def execute(self, sql, params=(), timeout=None):
        return [{"id": 1, "title": "阳光两室", "layout": "两室一厅", "area": 60,
                 "rent": 2800, "building_name": "二区一巷二栋"}]


class _Planner:
    def invoke(self, messages):
        return type("Resp", (), {
            "content": "",
            "tool_calls": [{"name": "query_db", "args": {"query": ""}}],
        })()


class _Synthesizer:
    def invoke(self, messages):
        return type("Resp", (), {"content": "已为您找到房源。"})()


def _make_app(tmp_path):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "ck.db")) as saver:
            bundle = GraphBundle(
                router=_Router(),
                extractor=_Extractor(),
                planner=_Planner(),
                synthesizer=_Synthesizer(),
                executor=_Executor(),
                session_store=SessionStore(tmp_path / "app.db"),
            )
            bundle.graph = build_graph(checkpointer=saver)
            app.state.bundle = bundle
            yield

    app = FastAPI(lifespan=lifespan)
    app.include_router(chat_routes.router, prefix="/api/ai")
    app.include_router(session_routes.router, prefix="/api/ai")
    return app


def test_history_reads_and_delete_clears_session(tmp_path):
    with TestClient(_make_app(tmp_path)) as client:
        assert client.post("/api/ai/chat", json={"message": "找两室", "session_id": "s1"}).status_code == 200
        assert client.post("/api/ai/chat", json={"message": "那三室的呢", "session_id": "s1"}).status_code == 200

        resp = client.get("/api/ai/chat/s1/history")
        assert resp.status_code == 200
        body = resp.json()
        assert body["session_id"] == "s1"
        assert body["rounds"] == 2
        assert len(body["messages"]) == 4
        assert body["messages"][0]["role"] == "user"
        assert body["messages"][1]["role"] == "assistant"
        assert body["messages"][0]["content"] == "找两室"

        assert client.delete("/api/ai/chat/s1").status_code == 204
        assert client.get("/api/ai/chat/s1/history").status_code == 404


def test_history_404_for_unknown_session(tmp_path):
    with TestClient(_make_app(tmp_path)) as client:
        assert client.get("/api/ai/chat/nope/history").status_code == 404


def test_new_session_id_generated_in_meta(tmp_path):
    with TestClient(_make_app(tmp_path)) as client:
        resp = client.post("/api/ai/chat", json={"message": "找两室"})
        body = resp.text
        assert '"session_id"' in body
