from datetime import datetime, timedelta

import pytest

from guoxia_ai.kb.sync import SyncService


class _FakeSource:
    def __init__(self):
        self.since_calls: list[str] = []
        self.batches: list[dict] = []
        self.error: Exception | None = None

    async def fetch(self, since: str = "") -> dict:
        self.since_calls.append(since)
        if self.error is not None:
            raise self.error
        return self.batches.pop(0) if self.batches else {"items": [], "deleted_keys": []}


class _FakeStore:
    def __init__(self, fail_upsert: bool = False):
        self.upsert_calls: list[list[str]] = []
        self.delete_calls: list[list[str]] = []
        self.fail_upsert = fail_upsert

    def upsert(self, ids, texts, metadatas):
        if self.fail_upsert:
            raise RuntimeError("store write failed")
        self.upsert_calls.append(list(ids))

    def delete_keys(self, keys):
        self.delete_calls.append(list(keys))


def _faq(key: str, updated_at: str) -> dict:
    return {"type": "faq", "key": key, "question": f"问题 {key}", "answer": "答案", "updated_at": updated_at}


@pytest.fixture
def service(tmp_path):
    source = _FakeSource()
    store = _FakeStore()
    sync = SyncService(source, store, tmp_path / "watermark.json")
    return sync, source, store


async def test_watermark_advances_to_max_updated(service):
    sync, source, store = service
    source.batches.append(
        {
            "items": [_faq("faq:1", "2026-11-30T10:00:00"), _faq("faq:2", "2026-11-30T10:00:05")],
            "deleted_keys": [],
        }
    )
    stats = await sync.sync_once()
    assert stats["items"] == 2 and stats["chunks"] == 2
    assert sync.load_watermark() == "2026-11-30T10:00:05"

    await sync.sync_once()
    assert source.since_calls == ["", "2026-11-30T10:00:05"]
    assert len(store.upsert_calls) == 1  # 空批次不重复写


async def test_interrupted_rerun_is_idempotent(service):
    sync, source, store = service
    store.fail_upsert = True
    source.batches.append(
        {"items": [_faq("faq:1", "2026-11-30T10:00:00")], "deleted_keys": []}
    )
    source.batches.append(
        {"items": [_faq("faq:1", "2026-11-30T10:00:00")], "deleted_keys": []}
    )
    with pytest.raises(RuntimeError):
        await sync.sync_once()
    assert sync.load_watermark() == ""  # 失败不推进水位

    store.fail_upsert = False
    await sync.sync_once()
    assert sync.load_watermark() == "2026-11-30T10:00:00"
    assert store.upsert_calls == [["faq:1"]]  # 稳定 key 覆盖写入


async def test_deletion_propagation(service):
    sync, source, store = service
    source.batches.append(
        {
            "items": [_faq("faq:3", "2026-11-30T10:00:00")],
            "deleted_keys": ["doc:9"],
        }
    )
    stats = await sync.sync_once()
    assert stats["deleted"] == 1
    assert store.delete_calls == [["doc:9"]]


class _FakeClock:
    def __init__(self):
        self.now = datetime(2026, 11, 30, 10, 0, 0)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, minutes: int) -> None:
        self.now += timedelta(minutes=minutes)


async def test_consecutive_failure_alert_after_15_minutes(tmp_path, caplog):
    clock = _FakeClock()
    source = _FakeSource()
    source.error = RuntimeError("content source down")
    sync = SyncService(source, _FakeStore(), tmp_path / "w.json", clock=clock)

    with pytest.raises(RuntimeError):
        await sync.sync_once()
    assert "连续失败" not in caplog.text

    clock.advance(16)
    with pytest.raises(RuntimeError):
        await sync.sync_once()
    assert "连续失败超过" in caplog.text


async def test_success_resets_failure_window(tmp_path, caplog):
    clock = _FakeClock()
    source = _FakeSource()
    sync = SyncService(source, _FakeStore(), tmp_path / "w.json", clock=clock)

    source.error = RuntimeError("down")
    with pytest.raises(RuntimeError):
        await sync.sync_once()

    source.error = None
    source.batches.append({"items": [], "deleted_keys": []})
    await sync.sync_once()

    clock.advance(20)
    source.error = RuntimeError("down again")
    caplog.clear()
    with pytest.raises(RuntimeError):
        await sync.sync_once()
    assert "连续失败超过" not in caplog.text  # 窗口已重置
