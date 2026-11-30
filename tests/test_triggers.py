import asyncio

from fastapi.testclient import TestClient

from guoxia_ai.config import load_settings
from guoxia_ai.kb.sync import SyncService
from guoxia_ai.kb.triggers import SyncTriggers
from guoxia_ai.main import app
from guoxia_ai.routes import kb as kb_routes


class _FlakySource:
    def __init__(self):
        self.down = True
        self.since_calls: list[str] = []

    async def fetch(self, since: str = "") -> dict:
        self.since_calls.append(since)
        if self.down:
            raise RuntimeError("content source unreachable")
        return {
            "items": [
                {
                    "type": "faq",
                    "key": "faq:1",
                    "question": "问题",
                    "answer": "答案",
                    "updated_at": "2026-11-30T10:00:00",
                }
            ],
            "deleted_keys": [],
        }


class _FakeStore:
    def __init__(self):
        self.upsert_calls: list[list[str]] = []

    def upsert(self, ids, texts, metadatas):
        self.upsert_calls.append(list(ids))

    def delete_keys(self, keys):
        pass


async def test_startup_does_not_block_when_source_down_and_retries(tmp_path):
    source = _FlakySource()
    store = _FakeStore()
    sync = SyncService(source, store, tmp_path / "watermark.json")
    triggers = SyncTriggers(sync, interval_minutes=60)
    try:
        triggers.start()
        await triggers._task  # 启动同步失败也不向进程抛出

        source.down = False
        triggers.trigger()
        await triggers._task
        assert store.upsert_calls == [["faq:1"]]
    finally:
        triggers.shutdown()


class _FakeTriggers:
    def __init__(self):
        self.calls = 0

    def trigger(self):
        self.calls += 1


def test_webhook_requires_internal_token(monkeypatch):
    monkeypatch.setattr(
        kb_routes, "settings", load_settings({"CENTER_INTERNAL_TOKEN": "secret"})
    )
    client = TestClient(app)
    resp = client.post("/api/internal/kb/sync", headers={"X-Internal-Token": "wrong"})
    assert resp.status_code == 401


def test_webhook_triggers_sync_with_valid_token(monkeypatch):
    monkeypatch.setattr(
        kb_routes, "settings", load_settings({"CENTER_INTERNAL_TOKEN": "secret"})
    )
    fake = _FakeTriggers()
    app.state.kb_triggers = fake
    client = TestClient(app)
    resp = client.post("/api/internal/kb/sync", headers={"X-Internal-Token": "secret"})
    assert resp.status_code == 200
    assert resp.json() == {"accepted": True}
    assert fake.calls == 1
