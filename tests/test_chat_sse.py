import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from guoxia_ai.agent.graph import GraphBundle
from guoxia_ai.routes import chat as chat_routes


class _FakeGraph:
    def __init__(self, answer="测试回答", sources=None):
        self.answer = answer
        self.sources = sources or []

    async def ainvoke(self, state, config=None):
        return {"answer": self.answer, "sources": self.sources}

    async def aget_state(self, config):
        return type("S", (), {"values": {"messages": []}})()

    async def adelete_thread(self, thread_id):
        pass


def _make_app(bundle: GraphBundle) -> FastAPI:
    app = FastAPI()
    app.state.bundle = bundle
    app.include_router(chat_routes.router, prefix="/api/ai")
    return app


def _parse_events(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        events.append((name, data))
    return events


def test_chat_returns_full_event_sequence():
    client = TestClient(_make_app(GraphBundle(graph=_FakeGraph())))
    resp = client.post("/api/ai/chat", json={"message": "你好"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_events(resp.text)
    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert names[1] == "status"
    assert names[-1] == "done"
    assert "error" not in names

    answer = "".join(data["text"] for name, data in events if name == "token")
    assert answer == "测试回答"
    assert events[0][1]["session_id"]
    assert isinstance(events[-1][1]["sources"], list)


def test_session_id_is_reused_when_provided():
    client = TestClient(_make_app(GraphBundle(graph=_FakeGraph())))
    resp = client.post(
        "/api/ai/chat", json={"message": "你好", "session_id": "abc123"}
    )
    meta = _parse_events(resp.text)[0][1]
    assert meta["session_id"] == "abc123"


class _BoomGraph(_FakeGraph):
    async def ainvoke(self, state, config=None):
        raise RuntimeError("internal boom detail")


def test_chat_returns_friendly_error_event():
    client = TestClient(_make_app(GraphBundle(graph=_BoomGraph())))
    resp = client.post("/api/ai/chat", json={"message": "你好"})
    events = _parse_events(resp.text)
    assert events[-1][0] == "error"
    assert "boom" not in events[-1][1]["message"]


def test_output_phone_is_remasked_before_push():
    answer = "请联系 13800138000 咨询"
    client = TestClient(_make_app(GraphBundle(graph=_FakeGraph(answer=answer))))
    resp = client.post("/api/ai/chat", json={"message": "你好"})
    events = _parse_events(resp.text)
    pushed = "".join(data["text"] for name, data in events if name == "token")
    assert "13800138000" not in pushed
    assert "138****8000" in pushed
