import json

from fastapi.testclient import TestClient

from guoxia_ai.main import app
from guoxia_ai.routes import chat as chat_routes

client = TestClient(app)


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
    assert answer
    assert events[0][1]["session_id"]
    assert isinstance(events[-1][1]["sources"], list)


def test_session_id_is_reused_when_provided():
    resp = client.post(
        "/api/ai/chat", json={"message": "你好", "session_id": "abc123"}
    )
    meta = _parse_events(resp.text)[0][1]
    assert meta["session_id"] == "abc123"


class _BoomGraph:
    async def ainvoke(self, state):
        raise RuntimeError("internal boom detail")


def test_chat_returns_friendly_error_event(monkeypatch):
    monkeypatch.setattr(chat_routes, "_graph", _BoomGraph())
    resp = client.post("/api/ai/chat", json={"message": "你好"})
    events = _parse_events(resp.text)
    assert events[-1][0] == "error"
    assert "boom" not in events[-1][1]["message"]
