"""护栏：越界拒答固定文案、手机号出入双向脱敏、单轮与日预算、FREE_SQL 开关判定。

固定文案是产品口径，改动需与运营确认；脱敏在进模型前与出答案后各执行一次。
"""

import asyncio
import logging
import math
import re
import sqlite3
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)

CUSTOMER_SERVICE = "0755-36527999"

CHITCHAT_REFUSAL = (
    "您好，我是轻亭看房智能管家，目前只回答看房、租房相关的问题。"
    f"您可以拨打客服电话 {CUSTOMER_SERVICE} 咨询。"
)
NO_ANSWER_REFUSAL = (
    f"抱歉，暂时没有找到相关信息。您可以拨打客服电话 {CUSTOMER_SERVICE} 咨询。"
)
PROPERTY_NO_MATCH_COPY = (
    f"暂时没有找到符合您条件的房源，您可以调整筛选条件后再试，或拨打客服电话 {CUSTOMER_SERVICE} 咨询。"
)
BUILDING_NO_MATCH_COPY = (
    f"暂时没有找到相关楼栋信息，您可以换个名称再试，或拨打客服电话 {CUSTOMER_SERVICE} 咨询。"
)
BUDGET_EXCEEDED_COPY = (
    f"今日咨询服务已达上限，请明天再来，或拨打客服电话 {CUSTOMER_SERVICE} 咨询。"
)
TURN_TOO_LONG_COPY = "本次问题或对话内容过长，请精简后重试，或开启新话题。"
SERVICE_UNAVAILABLE_COPY = "服务暂不可用，请稍后再试"

_PHONE_PLAIN = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
_PHONE_DASHED = re.compile(r"(?<!\d)(1[3-9]\d)-(\d{4})-(\d{4})(?!\d)")


def mask_phone(text: str) -> str:
    """手机号掩码：13800138000 → 138****8000；138-0013-8000 → 138-****-8000。"""
    masked = _PHONE_DASHED.sub(lambda m: f"{m.group(1)}-****-{m.group(3)}", text)
    return _PHONE_PLAIN.sub(lambda m: f"{m.group(1)[:3]}****{m.group(1)[-4:]}", masked)


def estimate_tokens(text: str) -> int:
    """中英混排近似：每 2 字符约 1 token，至少 1。"""
    return max(1, math.ceil(len(text or "") / 2))


def _today() -> str:
    return date.today().isoformat()


class BudgetTracker:
    """日预算与单轮 token 上限；daily_cap=0 表示不限。持久化在 SQLite。"""

    def __init__(self, db_path: str | Path, daily_cap: int = 0, clock=None):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.daily_cap = daily_cap
        self._clock = clock or _today
        self._lock = asyncio.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS daily_budget ("
                "day TEXT PRIMARY KEY, tokens INTEGER NOT NULL)"
            )

    def used_today(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT tokens FROM daily_budget WHERE day = ?", (self._clock(),)
            ).fetchone()
        return row[0] if row else 0

    def remaining_today(self) -> int | None:
        if self.daily_cap <= 0:
            return None
        return max(0, self.daily_cap - self.used_today())

    async def check(self, *texts: str) -> tuple[bool, str | None]:
        """预算是否允许本轮消耗 texts 的总 token；返回 (allowed, 拒绝文案)。"""
        if self.daily_cap <= 0:
            return True, None
        async with self._lock:
            remaining = self.remaining_today()
        need = sum(estimate_tokens(t) for t in texts)
        if remaining is not None and need > remaining:
            return False, BUDGET_EXCEEDED_COPY
        return True, None

    async def spend(self, *texts: str) -> None:
        if self.daily_cap <= 0:
            return
        tokens = sum(estimate_tokens(t) for t in texts)
        async with self._lock:
            await asyncio.to_thread(self._add_tokens, tokens)

    def _add_tokens(self, tokens: int) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO daily_budget (day, tokens) VALUES (?, ?) "
                "ON CONFLICT(day) DO UPDATE SET tokens = tokens + excluded.tokens",
                (self._clock(), tokens),
            )
