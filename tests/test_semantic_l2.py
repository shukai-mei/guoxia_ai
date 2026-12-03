"""L2 双模式答题与多视角裁判：注入语料、失败标记、并行打分与全达标判定。"""

from evals.semantic import (
    ANSWER_SYSTEM_PROMPT,
    AgentAnswerer,
    BareAnswerer,
    Judge,
    MockBareAnswerer,
    MockJudge,
    _parse_judgement,
    judge_all,
)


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


CORPUS = [{"text": "如何预约看房？在房源详情页填写姓名即可。"}]
GOLDEN = "在房源详情页填写姓名即可。"


def test_bare_answerer_injects_corpus_into_prompt():
    model = _FakeModel(content="在房源详情页填写姓名即可。")
    answerer = BareAnswerer(model, "deepseek-chat")
    assert answerer.answer("怎么预约？", CORPUS) == "在房源详情页填写姓名即可。"
    system, user = model.calls[0]
    assert system[0] == "system" and "仅依据给定资料" in system[1]
    assert "如何预约看房？" in user[1] and "怎么预约？" in user[1]


def test_bare_answerer_failure_returns_none():
    answerer = BareAnswerer(_FakeModel(error=RuntimeError("down")), "deepseek-chat")
    assert answerer.answer("怎么预约？", CORPUS) is None


def test_bare_answerer_empty_output_returns_none():
    answerer = BareAnswerer(_FakeModel(content="  "), "deepseek-chat")
    assert answerer.answer("怎么预约？", CORPUS) is None


def test_mock_bare_answerer_returns_corpus_text():
    answerer = MockBareAnswerer()
    assert answerer.answer("任意问题", CORPUS) == CORPUS[0]["text"]
    assert answerer.answer("任意问题", []) is None


async def test_agent_answerer_returns_answer_sources_and_trace():
    async def chat(question):
        assert question == "怎么预约？"
        return "答案文本", [{"label": "《看房须知》"}], False, "trace-1"

    answerer = AgentAnswerer(chat)
    answer, sources, trace_id = await answerer.answer("怎么预约？")
    assert answer == "答案文本"
    assert sources == [{"label": "《看房须知》"}]
    assert trace_id == "trace-1"


async def test_agent_answerer_failure_returns_none():
    async def chat(question):
        raise RuntimeError("chat down")

    answerer = AgentAnswerer(chat)
    answer, sources, trace_id = await answerer.answer("怎么预约？")
    assert answer is None and sources == [] and trace_id is None


def test_parse_judgement_accepts_json_and_extracts_embedded():
    assert _parse_judgement('{"score": 8, "reason": "要点齐全"}') == {
        "score": 8,
        "reason": "要点齐全",
    }
    assert _parse_judgement('评分：{"score": 7, "reason": "基本一致"}')["score"] == 7
    assert _parse_judgement('{"score": "8", "reason": "ok"}')["score"] == 8


def test_parse_judgement_rejects_malformed():
    assert _parse_judgement("没有 JSON") is None
    assert _parse_judgement('{"score": 11, "reason": "越界"}') is None
    assert _parse_judgement('{"score": -1, "reason": "越界"}') is None
    assert _parse_judgement('{"score": 8}') is None
    assert _parse_judgement('{"score": true, "reason": "布尔"}') is None


def test_judge_scores_with_view_prompt():
    model = _FakeModel(content='{"score": 9, "reason": "一致"}')
    judge = Judge(model, "qwen-plus", "信息一致性")
    assert judge.score(GOLDEN, GOLDEN) == {"score": 9, "reason": "一致"}
    system, user = model.calls[0]
    assert "信息一致性" in system[1]
    assert GOLDEN in user[1]


def test_judge_failure_returns_none():
    judge = Judge(_FakeModel(error=RuntimeError("down")), "qwen-plus", "信息一致性")
    assert judge.score(GOLDEN, "答案") is None


def test_mock_judge_contains_rule():
    judge = MockJudge("信息一致性")
    assert judge.score(GOLDEN, f"前缀{GOLDEN}后缀") == {
        "score": 10,
        "reason": "与参考答案一致",
    }
    assert judge.score(GOLDEN, "无关回答")["score"] == 0
    assert judge.score(GOLDEN, "")["score"] == 0


def test_judge_all_requires_every_judge_above_threshold():
    golden = "参考答案"

    class _Fixed:
        def __init__(self, view, score):
            self.view = view
            self._score = score

        def score(self, g, a):
            return {"score": self._score, "reason": "r"}

    result = judge_all(
        golden, "候选", [_Fixed("信息一致性", 8), _Fixed("完整性", 7)], threshold=7
    )
    assert result["passed"] is True
    assert result["execution_failed"] is False
    assert [v["view"] for v in result["verdicts"]] == ["信息一致性", "完整性"]

    result = judge_all(
        golden, "候选", [_Fixed("信息一致性", 8), _Fixed("完整性", 6)], threshold=7
    )
    assert result["passed"] is False
    assert result["execution_failed"] is False


def test_judge_all_marks_execution_failed_when_judge_down():
    class _Broken:
        def __init__(self, view):
            self.view = view

        def score(self, g, a):
            return None

    result = judge_all("金标", "候选", [_Broken("信息一致性")], threshold=7)
    assert result["execution_failed"] is True
    assert result["passed"] is False
    assert result["verdicts"] == [{"view": "信息一致性", "score": None, "reason": None}]
