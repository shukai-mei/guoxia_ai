import asyncio

from guoxia_ai.agent.guardrails import (
    BUDGET_EXCEEDED_COPY,
    CHITCHAT_REFUSAL,
    CUSTOMER_SERVICE,
    NO_ANSWER_REFUSAL,
    TURN_TOO_LONG_COPY,
    BudgetTracker,
    estimate_tokens,
    mask_phone,
)


def test_mask_phone_plain():
    assert mask_phone("联系我 13800138000 谢谢") == "联系我 138****8000 谢谢"


def test_mask_phone_dashed():
    assert mask_phone("电话 138-0013-8000 哦") == "电话 138-****-8000 哦"


def test_mask_phone_multiple():
    text = "两个 13800138000 和 13911112222"
    assert "13800138000" not in mask_phone(text)
    assert "13911112222" not in mask_phone(text)


def test_mask_phone_no_match_unchanged():
    assert mask_phone("没有电话") == "没有电话"


def test_refusal_copies_are_fixed_and_contain_service_line():
    for copy in (CHITCHAT_REFUSAL, NO_ANSWER_REFUSAL, BUDGET_EXCEEDED_COPY):
        assert CUSTOMER_SERVICE in copy
    assert "客服" in TURN_TOO_LONG_COPY or "新话题" in TURN_TOO_LONG_COPY


def test_estimate_tokens_rounds_up():
    assert estimate_tokens("") == 1
    assert estimate_tokens("ab") == 1
    assert estimate_tokens("abc") == 2


async def test_budget_daily_cap_exhausted(tmp_path):
    tracker = BudgetTracker(tmp_path / "b.db", daily_cap=10)
    await tracker.spend("一二三四五六七八九十一二三四五六七八九十")  # 20 字 ≈ 10 tokens
    assert tracker.remaining_today() == 0
    allowed, copy = await tracker.check("短")
    assert not allowed
    assert copy == BUDGET_EXCEEDED_COPY


async def test_budget_spend_accumulates(tmp_path):
    tracker = BudgetTracker(tmp_path / "b.db", daily_cap=1000)
    await tracker.spend("你好呀")
    assert tracker.used_today() == estimate_tokens("你好呀")


async def test_budget_disabled_when_cap_zero(tmp_path):
    tracker = BudgetTracker(tmp_path / "b.db", daily_cap=0)
    allowed, _ = await tracker.check("x" * 10000)
    assert allowed
    assert tracker.remaining_today() is None


async def test_budget_isolated_by_day(tmp_path):
    holder = {"day": "2026-11-30"}
    tracker = BudgetTracker(tmp_path / "b.db", daily_cap=1000, clock=lambda: holder["day"])
    await tracker.spend("你好")
    assert tracker.used_today() == estimate_tokens("你好")
    holder["day"] = "2026-12-01"  # 第二天独立计数
    assert tracker.used_today() == 0
    allowed, _ = await tracker.check("x" * 100)
    assert allowed


def test_budget_check_is_async_safe(tmp_path):
    tracker = BudgetTracker(tmp_path / "b.db", daily_cap=1000)

    async def main():
        await asyncio.gather(*(tracker.spend("你好") for _ in range(10)))
        return tracker.used_today()

    total = asyncio.run(main())
    assert total == 10 * estimate_tokens("你好")
