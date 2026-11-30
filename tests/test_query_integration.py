import os

import pytest

from guoxia_ai.query.executor import QueryExecutor, QueryTimeoutError, parse_dsn
from guoxia_ai.query.templates import build_building_query, build_property_query

DSN = os.environ.get("MYSQL_READONLY_DSN", "")
pytestmark = pytest.mark.skipif(not DSN, reason="MYSQL_READONLY_DSN 未配置，跳过集成测试")


def test_parse_dsn():
    parsed = parse_dsn("mysql://user:pa%40ss@example.com:3307/lease_db")
    assert parsed == {
        "host": "example.com",
        "port": 3307,
        "user": "user",
        "password": "pa@ss",
        "db": "lease_db",
    }


def test_parse_dsn_rejects_non_mysql():
    with pytest.raises(ValueError):
        parse_dsn("postgres://u:p@h/db")


@pytest.fixture
async def executor():
    ex = QueryExecutor(DSN, statement_timeout=2.0)
    yield ex
    await ex.close()


async def test_property_query_runs_against_daily(executor):
    query = build_property_query({"layout": "两室"})
    rows = await executor.execute(query.sql, query.params)
    assert isinstance(rows, list)
    assert all(row["layout"].startswith("两室") for row in rows)


async def test_building_query_runs_against_daily(executor):
    query = build_building_query({})
    rows = await executor.execute(query.sql, query.params)
    assert isinstance(rows, list)
    for row in rows:
        assert "name" in row


async def test_empty_result_relaxes_once(executor):
    params = {"layout": "两室", "rent_max": 1}
    query = build_property_query(params)
    rows = await executor.execute(query.sql, query.params)
    assert rows == []

    relaxed = build_property_query(params, relax_budget=True)
    relaxed_rows = await executor.execute(relaxed.sql, relaxed.params)
    assert len(relaxed_rows) >= len(rows)
    assert all(row["rent"] <= 100000 for row in relaxed_rows)


async def test_timeout_kills_query_and_pool_stays_healthy(executor):
    with pytest.raises(QueryTimeoutError):
        await executor.execute("SELECT SLEEP(5)", (), timeout=0.3)
    rows = await executor.execute("SELECT 1 AS one", ())
    assert rows == [{"one": 1}]
