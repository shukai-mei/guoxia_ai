"""同步触发：启动后台同步（不阻塞）、周期轮询、webhook 即时通知。"""

import asyncio
import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from .sync import SyncService

logger = logging.getLogger(__name__)


class SyncTriggers:
    def __init__(
        self,
        sync: SyncService,
        interval_minutes: int = 5,
        scheduler: AsyncIOScheduler | None = None,
    ):
        self.sync = sync
        self.interval_minutes = interval_minutes
        self._scheduler = scheduler or AsyncIOScheduler()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._scheduler.add_job(
            self._periodic,
            "interval",
            minutes=self.interval_minutes,
            max_instances=1,
            coalesce=True,
        )
        self._scheduler.start()
        self._task = asyncio.create_task(self._run_safely("startup"))

    def trigger(self) -> None:
        self._task = asyncio.create_task(self._run_safely("webhook"))

    def _periodic(self) -> None:
        asyncio.create_task(self._run_safely("periodic"))

    async def _run_safely(self, origin: str) -> None:
        try:
            stats = await self.sync.sync_once()
            logger.info("知识库同步完成(%s): %s", origin, stats)
        except Exception:
            logger.warning("知识库同步失败(%s)，转入后台重试", origin)

    def shutdown(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
        if self._task is not None and not self._task.done():
            self._task.cancel()
