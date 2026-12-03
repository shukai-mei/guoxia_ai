"""问题生成器：由金标回复反推问题，覆盖生成失败标记与 mock 确定性。"""

from evals.semantic import GENERATE_SYSTEM_PROMPT, MockGenerator, QuestionGenerator


class _FakeModel:
    def __init__(self, content=None, error: Exception | None = None):
        self._content = content
        self._error = error
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(messages)
        if self._error is not None:
            raise self._error
        return type("Resp", (), {"content": self._content})()


def test_generator_returns_question_from_answer():
    model = _FakeModel(content="  怎么预约看房？\n")
    generator = QuestionGenerator(model, "qwen-generator")
    assert generator.generate("在房源详情页填写姓名即可。") == "怎么预约看房？"
    assert len(model.calls) == 1
    system, user = model.calls[0]
    assert system[0] == "system" and "反推" in system[1]
    assert "在房源详情页填写姓名即可。" in user[1]


def test_generator_marks_failure_on_model_error():
    generator = QuestionGenerator(_FakeModel(error=RuntimeError("api down")), "qwen")
    assert generator.generate("任意金标回复") is None


def test_generator_marks_failure_on_empty_output():
    generator = QuestionGenerator(_FakeModel(content="  "), "qwen")
    assert generator.generate("任意金标回复") is None


def test_generator_handles_content_parts():
    model = _FakeModel(content=["请", "问", "怎么签约"])
    generator = QuestionGenerator(model, "qwen")
    assert generator.generate("金标") == "请问怎么签约"


def test_mock_generator_is_deterministic():
    generator = MockGenerator()
    answer = "如有满意房源，可联系管家走签约流程。"
    assert generator.generate(answer) == generator.generate(answer)
    assert generator.generate(answer).startswith("请问：")
