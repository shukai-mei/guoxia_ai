from datetime import datetime, timedelta

from guoxia_ai.agent.memory import (
    MemoryManager,
    SessionStore,
    is_anaphoric,
    normalize_question,
)

HUMAN = {"type": "human", "content": "帮我找两室一厅"}


class _FakeSummarizer:
    def invoke(self, messages):
        content = f"摘要：用户找过两室一厅房源，预算 3000。"
        return type("R", (), {"content": content})()


def _round(text: str) -> list[dict]:
    return [HUMAN, {"type": "ai", "content": text}]


def test_is_anaphoric_true_for_markers():
    assert is_anaphoric("那 2000 以内的呢")
    assert is_anaphoric("那三区的呢")
    assert is_anaphoric("换成三室")
    assert is_anaphoric("再看看别的")


def test_is_anaphoric_false_for_standalone():
    assert not is_anaphoric("帮我找两室一厅的房子")
    assert not is_anaphoric("有没有电梯房")


def test_normalize_question_strips_whitespace():
    assert normalize_question(" 两室 一厅 ") == "两室一厅"


async def test_compact_keeps_history_when_under_budget():
    memory = MemoryManager(_FakeSummarizer(), token_budget=10000, recent_rounds=2)
    messages = _round("a") * 2
    compacted = await memory.compact(messages)
    assert len(compacted) == 4
    assert compacted[0]["content"] == "帮我找两室一厅"


async def test_compact_summarizes_when_over_budget():
    memory = MemoryManager(_FakeSummarizer(), token_budget=200, recent_rounds=2)
    messages = _round("很长的历史" * 20) * 5  # 10 条消息，约 270 tokens
    compacted = await memory.compact(messages)
    assert len(compacted) == 1 + 4  # 摘要 + 最近 2 轮
    assert compacted[0]["content"].startswith("此前对话摘要")
    assert "用户找过两室一厅" in compacted[0]["content"]  # 只留事实
    total_chars = sum(len(m["content"]) for m in compacted)
    assert total_chars <= 200 * 2  # 总量不超预算（1 token ≈ 2 字符）


async def test_compact_summary_replaces_old_messages():
    memory = MemoryManager(_FakeSummarizer(), token_budget=10, recent_rounds=1)
    messages = [HUMAN, {"type": "ai", "content": "旧结论：没有房源"}] + _round("新")
    compacted = await memory.compact(messages)
    assert all("旧结论" not in m["content"] for m in compacted)
    assert compacted[0]["content"].startswith("此前对话摘要")


async def test_session_touch_and_get_meta(tmp_path):
    store = SessionStore(tmp_path / "s.db")
    assert await store.touch("t1") == 1
    assert await store.touch("t1") == 2
    meta = store.get_meta("t1")
    assert meta["message_count"] == 2
    assert meta["updated_at"]


async def test_session_delete_removes_meta(tmp_path):
    store = SessionStore(tmp_path / "s.db")
    await store.touch("t1")
    await store.delete("t1")
    assert store.get_meta("t1") is None


async def test_session_cleanup_only_removes_stale(tmp_path):
    store = SessionStore(tmp_path / "s.db")
    await store.touch("fresh")
    now = datetime.now()
    removed = await store.cleanup(max_age_days=7, now=now)
    assert removed == 0
    assert store.get_meta("fresh") is not None

    stale = SessionStore(tmp_path / "s2.db")
    await stale.touch("old")
    assert await stale.cleanup(max_age_days=7, now=now + timedelta(days=8)) == 1
    assert stale.get_meta("old") is None


async def test_semantic_cache_roundtrip(tmp_path):
    store = SessionStore(tmp_path / "s.db")
    assert await store.cache_get(normalize_question("两室多少钱")) is None
    await store.cache_put(normalize_question("两室多少钱"), "3000 元", [{"label": "参考常见问题"}])
    hit = await store.cache_get(normalize_question(" 两室 多少钱 "))
    assert hit["answer"] == "3000 元"
    assert hit["sources"][0]["label"] == "参考常见问题"
