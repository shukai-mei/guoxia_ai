"""语料同步：行级水位（内容源服务端时间戳）+ 幂等 upsert + 删除传播 + 连续失败告警。

水位规则：
- 水位只存内容源返回的 updated_at（服务端时间），本机时钟不参与比较；
- since 为包含式（>=），重复下发的条目按稳定 key 覆盖，天然幂等；
- 水位仅在本轮全部写入成功后推进到 max(updated_at)，中断重跑不丢不重；
- 空批次不推进水位（避免跳过与读取并发写入的条目），代价是空库反复全量拉取。
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Protocol

from .chunking import chunk_item
from .store import KnowledgeStore

logger = logging.getLogger(__name__)

ALERT_AFTER = timedelta(minutes=15)


class SyncSource(Protocol):
    async def fetch(self, since: str = "") -> dict: ...


class SyncService:
    def __init__(
        self,
        source: SyncSource,
        store: KnowledgeStore,
        watermark_path: str | Path,
        alert_after: timedelta = ALERT_AFTER,
        clock: Callable[[], datetime] = datetime.now,
    ):
        self.source = source
        self.store = store
        self.watermark_path = Path(watermark_path)
        self.alert_after = alert_after
        self._clock = clock
        self._first_failure: datetime | None = None

    def load_watermark(self) -> str:
        try:
            data = json.loads(self.watermark_path.read_text(encoding="utf-8"))
            return str(data.get("watermark") or "")
        except (FileNotFoundError, json.JSONDecodeError):
            return ""

    def _save_watermark(self, watermark: str) -> None:
        self.watermark_path.parent.mkdir(parents=True, exist_ok=True)
        self.watermark_path.write_text(
            json.dumps({"watermark": watermark}, ensure_ascii=False), encoding="utf-8"
        )

    async def sync_once(self) -> dict:
        watermark = self.load_watermark()
        try:
            batch = await self.source.fetch(since=watermark)
        except Exception as exc:
            self._record_failure()
            logger.error("知识库同步失败: %s", exc)
            raise

        stats = {"items": 0, "chunks": 0, "deleted": 0}
        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict] = []
        max_updated = watermark
        for item in batch.get("items", []):
            stats["items"] += 1
            for chunk in chunk_item(item):
                ids.append(chunk.id)
                texts.append(chunk.text)
                metadatas.append(chunk.metadata)
                stats["chunks"] += 1
            updated = item.get("updated_at") or ""
            if updated and (not max_updated or updated > max_updated):
                max_updated = updated

        if ids:
            self.store.upsert(ids, texts, metadatas)
        deleted = list(batch.get("deleted_keys") or [])
        if deleted:
            self.store.delete_keys(deleted)
            stats["deleted"] = len(deleted)

        if max_updated and max_updated != watermark:
            self._save_watermark(max_updated)
        self._record_success()
        return stats

    def _record_failure(self) -> None:
        now = self._clock()
        if self._first_failure is None:
            self._first_failure = now
            return
        if now - self._first_failure >= self.alert_after:
            logger.warning("知识库同步连续失败超过 %s，语料可能陈旧", self.alert_after)

    def _record_success(self) -> None:
        self._first_failure = None
