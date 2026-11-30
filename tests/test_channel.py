import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from guoxia_ai.query.channel import FreeSqlChannel
from guoxia_ai.query.executor import QueryTimeoutError
from guoxia_ai.query.sqlgen import FreeSqlGenerator

GOOD_SQL = (
    "SELECT p.id, p.title FROM t_property p "
    "WHERE p.status = 'AVAILABLE' AND p.rent_status = 'PENDING_RENT' LIMIT 20"
)
BAD_SQL = "SELECT p.id FROM t_property p"  # 缺 LIMIT
INJECTION_SQL = "SELECT p.id FROM t_property p INTO OUTFILE '/tmp/x' LIMIT 20"


class _ScriptedModel(BaseChatModel):
    """按调用次序依次返回脚本化内容。"""

    def __init__(self, answers: list[str]):
        super().__init__()
        self._answers = list(answers)
        self._calls = 0

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._calls += 1
        content = self._answers.pop(0) if self._answers else ""
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=content))]
        )


def _sql_answer(sql: str) -> str:
    return json.dumps({"sql": sql, "reasoning": "测试"}, ensure_ascii=False)


class _FakeExecutor:
    def __init__(self, rows=None, error: Exception | None = None):
        self._rows = rows if rows is not None else [{"id": 1}]
        self._error = error
        self.executed_sql: list[str] = []

    async def execute(self, sql, params=(), timeout=None):
        self.executed_sql.append(sql)
        if self._error is not None:
            raise self._error
        return self._rows


def _channel(model, executor=None):
    return FreeSqlChannel(
        FreeSqlGenerator(model=model),
        executor,
        timeout=0.5,
    )


async def test_valid_sql_executes_and_returns_rows():
    channel = _channel(_ScriptedModel([_sql_answer(GOOD_SQL)]), _FakeExecutor())
    outcome = await channel.run("找两室房源")
    assert outcome.rows == [{"id": 1}]
    assert outcome.validation.ok
    assert outcome.attempts == 1
    assert not outcome.degraded


async def test_validation_failure_retries_once_and_succeeds():
    model = _ScriptedModel([_sql_answer(BAD_SQL), _sql_answer(GOOD_SQL)])
    channel = _channel(model, _FakeExecutor())
    outcome = await channel.run("找两室房源")
    assert outcome.rows == [{"id": 1}]
    assert outcome.attempts == 2
    assert outcome.validation.ok


async def test_validation_failure_twice_degrades_without_execution():
    executor = _FakeExecutor()
    channel = _channel(_ScriptedModel([_sql_answer(BAD_SQL), _sql_answer(BAD_SQL)]), executor)
    outcome = await channel.run("找两室房源")
    assert outcome.degraded
    assert outcome.rows is None
    assert outcome.attempts == 2
    assert "LIMIT" in outcome.error
    assert executor.executed_sql == []


async def test_injection_is_refused_without_retry():
    model = _ScriptedModel([_sql_answer(INJECTION_SQL), _sql_answer(GOOD_SQL)])
    executor = _FakeExecutor()
    channel = _channel(model, executor)
    outcome = await channel.run("找两室房源")
    assert outcome.degraded
    assert outcome.injection
    assert outcome.attempts == 1
    assert model._calls == 1
    assert executor.executed_sql == []


async def test_parse_failure_triggers_self_correction_once():
    model = _ScriptedModel(["没有 JSON", _sql_answer(GOOD_SQL)])
    channel = _channel(model, _FakeExecutor())
    outcome = await channel.run("找两室房源")
    assert outcome.rows == [{"id": 1}]
    assert outcome.attempts == 2


async def test_execution_timeout_degrades():
    channel = _channel(
        _ScriptedModel([_sql_answer(GOOD_SQL)]),
        _FakeExecutor(error=QueryTimeoutError("超时")),
    )
    outcome = await channel.run("找两室房源")
    assert outcome.degraded
    assert "超时" in outcome.error


async def test_executor_error_degrades():
    channel = _channel(
        _ScriptedModel([_sql_answer(GOOD_SQL)]),
        _FakeExecutor(error=RuntimeError("连接失败")),
    )
    outcome = await channel.run("找两室房源")
    assert outcome.degraded
    assert "连接失败" in outcome.error
