"""自由 SQL 通道：生成 → 校验墙 → 失败自纠一次 → 执行；失败降级由图上路由接管。

注入特征命中直接拒绝（不自纠）；生成解析失败按校验失败处理（可自纠一次）。
执行超时/异常同样终止本通道，返回降级标记。
"""

import logging
import time
from dataclasses import dataclass, field

from .executor import QueryExecutor, QueryTimeoutError
from .sqlgen import FreeSqlGenerator
from .sqlguard import ValidationResult, validate_sql
from .sqllog import QueryLogger

logger = logging.getLogger(__name__)


@dataclass
class ChannelOutcome:
    rows: list[dict] | None = None
    sql: str | None = None
    path: str = "free_sql"
    validation: ValidationResult | None = None
    injection: bool = False
    executed: bool = False
    error: str | None = None
    attempts: int = 0

    @property
    def degraded(self) -> bool:
        return self.rows is None


class FreeSqlChannel:
    def __init__(
        self,
        generator: FreeSqlGenerator,
        executor: QueryExecutor | None,
        logger_: QueryLogger | None = None,
        timeout: float = 2.0,
        max_retries: int = 1,
    ):
        self.generator = generator
        self.executor = executor
        self.logger = logger_
        self.timeout = timeout
        self.max_retries = max_retries

    async def run(
        self, question: str, context: str = "", session_id: str = "", intent: str | None = None
    ) -> ChannelOutcome:
        """生成并执行自由 SQL；任何失败返回 degraded 结果（不含 rows）。"""
        started = time.monotonic()
        dynamic_shots = self._dynamic_shots()
        outcome = ChannelOutcome(attempts=1)

        generated = self.generator.generate(question, context, dynamic_shots)
        if generated is None:
            outcome.attempts += 1
            generated = self._retry(question, "", "输出解析失败，请只输出 JSON")
        sql = generated["sql"] if generated else ""
        outcome.sql = sql

        validation = validate_sql(sql) if sql else ValidationResult(ok=False, errors=["SQL 为空"])
        if not validation.ok and not validation.injection and self.max_retries > 0:
            outcome.attempts += 1
            corrected = self._retry(question, sql, validation.message)
            if corrected:
                sql = corrected["sql"]
                outcome.sql = sql
                validation = validate_sql(sql)

        outcome.validation = validation
        outcome.injection = validation.injection
        if not validation.ok:
            outcome.error = "校验未通过: " + validation.message
            await self._log(session_id, question, intent, outcome, started)
            return outcome

        if self.executor is None:
            outcome.error = "只读数据源未配置"
            await self._log(session_id, question, intent, outcome, started)
            return outcome

        try:
            outcome.rows = await self.executor.execute(sql, timeout=self.timeout)
            outcome.executed = True
        except QueryTimeoutError as exc:
            outcome.error = str(exc)
        except Exception as exc:
            outcome.error = f"执行失败: {exc}"

        await self._log(session_id, question, intent, outcome, started)
        return outcome

    def _retry(self, question: str, bad_sql: str, errors: str) -> dict | None:
        try:
            return self.generator.correct(question, bad_sql, errors)
        except Exception as exc:
            logger.warning("SQL 自纠调用失败: %s", exc)
            return None

    def _dynamic_shots(self) -> list[dict]:
        if self.logger is None:
            return []
        try:
            return self.logger.recent_free_sql_shots(limit=2)
        except Exception:
            return []

    async def _log(
        self, session_id: str, question: str, intent: str | None, outcome: ChannelOutcome, started: float
    ) -> None:
        if self.logger is None:
            return
        try:
            await self.logger.log(
                session_id=session_id,
                question=question,
                intent=intent,
                path="free_sql",
                sql=outcome.sql,
                validation_ok=bool(outcome.validation and outcome.validation.ok),
                execution_ok=outcome.executed and outcome.rows is not None,
                result_count=len(outcome.rows) if outcome.rows else 0,
                latency_ms=int((time.monotonic() - started) * 1000),
            )
        except Exception:
            logger.warning("查询日志写入失败", exc_info=True)
