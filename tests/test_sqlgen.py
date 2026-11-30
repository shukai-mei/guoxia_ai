import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from guoxia_ai.query.sqlgen import FreeSqlGenerator
from guoxia_ai.query.sqlguard import validate_sql


class _FakeModel(BaseChatModel):
    def __init__(self, answer: str):
        super().__init__()
        self._answer = answer
        self._calls: list[list] = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._calls.append([(getattr(m, "type", ""), getattr(m, "content", "")) for m in messages])
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self._answer))]
        )


GOOD_SQL = (
    "SELECT p.id, p.title, p.layout, p.area, p.rent FROM t_property p "
    "WHERE p.status = 'AVAILABLE' AND p.rent_status = 'PENDING_RENT' "
    "ORDER BY p.area DESC LIMIT 20"
)


def _good_answer():
    return json.dumps({"sql": GOOD_SQL, "reasoning": "按面积排序取在架房源"}, ensure_ascii=False)


def test_generate_returns_parsed_sql():
    model = _FakeModel(_good_answer())
    generator = FreeSqlGenerator(model=model)
    result = generator.generate("面积最大的在租房源有哪些")
    assert result["sql"] == GOOD_SQL
    assert result["reasoning"]


def test_generated_sql_parses_and_passes_wall():
    model = _FakeModel(_good_answer())
    generator = FreeSqlGenerator(model=model)
    result = generator.generate("面积最大的在租房源有哪些")
    validation = validate_sql(result["sql"])
    assert validation.ok, validation.message


def test_prompt_injects_full_schema_and_rules():
    model = _FakeModel(_good_answer())
    generator = FreeSqlGenerator(model=model)
    generator.generate("面积最大的在租房源有哪些")
    system = model._calls[0][0][1]
    assert "t_property" in system and "t_building" in system and "t_housekeeper" in system
    for column in ("ttlock_lock_id", "self_open_supported", "qr_object_key", "elevator_ratio"):
        assert column in system
    assert "LIMIT" in system
    assert "status" in system and "rent_status" in system


def test_prompt_injects_static_and_dynamic_few_shots():
    model = _FakeModel(_good_answer())
    generator = FreeSqlGenerator(model=model)
    generator.generate("面积最大的在租房源有哪些", dynamic_shots=[{"question": "q", "sql": "SELECT 1"}])
    system = model._calls[0][0][1]
    assert "二区一巷二栋" in system  # 静态 few-shot
    assert "SELECT 1" in system  # 动态 few-shot


def test_code_fence_output_is_stripped():
    model = _FakeModel("```json\n" + _good_answer() + "\n```")
    generator = FreeSqlGenerator(model=model)
    result = generator.generate("面积最大的在租房源有哪些")
    assert result["sql"] == GOOD_SQL


def test_unparseable_output_returns_none():
    model = _FakeModel("随便说点什么，没有 JSON")
    generator = FreeSqlGenerator(model=model)
    assert generator.generate("面积最大的在租房源有哪些") is None


def test_missing_sql_key_returns_none():
    model = _FakeModel('{"reasoning": "没有 sql"}')
    generator = FreeSqlGenerator(model=model)
    assert generator.generate("面积最大的在租房源有哪些") is None


def test_correct_includes_validation_errors():
    model = _FakeModel(_good_answer())
    generator = FreeSqlGenerator(model=model)
    result = generator.correct("面积最大的在租房源有哪些", "SELECT bad", "缺少 LIMIT 限制")
    assert result["sql"] == GOOD_SQL
    system = model._calls[0][0][1]
    assert "SELECT bad" in system and "缺少 LIMIT 限制" in system
