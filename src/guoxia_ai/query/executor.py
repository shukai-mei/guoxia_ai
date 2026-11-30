"""只读查询执行器：独立连接池 + 语句超时 kill。

超时处理：asyncio.wait_for 取消执行任务后关闭整个连接（断开 TCP 让服务端
终止执行中的查询），连接不再回池——aiomysql 池对 closed 连接只做丢弃。
"""

import asyncio
import logging
from urllib.parse import unquote, urlparse

import aiomysql

logger = logging.getLogger(__name__)


class QueryTimeoutError(RuntimeError):
    pass


def parse_dsn(dsn: str) -> dict:
    parsed = urlparse(dsn)
    if parsed.scheme != "mysql" or not parsed.hostname:
        raise ValueError(f"非法 MySQL DSN: {dsn}")
    return {
        "host": parsed.hostname,
        "port": parsed.port or 3306,
        "user": unquote(parsed.username or ""),
        "password": unquote(parsed.password or ""),
        "db": (parsed.path or "/").lstrip("/") or None,
    }


class QueryExecutor:
    def __init__(self, dsn: str, statement_timeout: float = 2.0, pool_size: int = 3):
        self._conn = parse_dsn(dsn)
        self.statement_timeout = statement_timeout
        self.pool_size = pool_size
        self._pool: aiomysql.Pool | None = None

    async def ensure_pool(self) -> aiomysql.Pool:
        if self._pool is None:
            self._pool = await aiomysql.create_pool(
                host=self._conn["host"],
                port=self._conn["port"],
                user=self._conn["user"],
                password=self._conn["password"],
                db=self._conn["db"],
                autocommit=True,
                minsize=1,
                maxsize=self.pool_size,
                charset="utf8mb4",
                connect_timeout=3,
            )
        return self._pool

    async def execute(
        self, sql: str, params: tuple = (), timeout: float | None = None
    ) -> list[dict]:
        limit = timeout if timeout is not None else self.statement_timeout
        pool = await self.ensure_pool()
        conn = await pool.acquire()
        cur: aiomysql.DictCursor | None = None
        killed = False
        try:
            cur = await conn.cursor(aiomysql.DictCursor)
            try:
                return await asyncio.wait_for(self._run(cur, sql, params), limit)
            except asyncio.TimeoutError:
                killed = True
                conn.close()  # 同步关闭 transport，服务端终止执行中的查询
                logger.warning("查询超过 %.1fs 已终止: %s", limit, sql[:100])
                raise QueryTimeoutError(f"查询超过 {limit}s 已终止") from None
        finally:
            if cur is not None and not killed:
                await cur.close()
            pool.release(conn)

    @staticmethod
    async def _run(cur: aiomysql.DictCursor, sql: str, params: tuple) -> list[dict]:
        await cur.execute(sql, params)
        return list(await cur.fetchall())

    async def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            await self._pool.wait_closed()
            self._pool = None
