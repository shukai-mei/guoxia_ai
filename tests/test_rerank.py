"""LLM 重排：单次调用、分数数组解析、非法输出与调用失败异常、空候选短路。"""

import pytest

from guoxia_ai.kb.rerank import LLMReranker, RerankUnavailable


class _FakeLLM:
    def __init__(self, content=None, exc=None):
        self.content = content
        self.exc = exc
        self.calls = 0
        self.last_messages = None

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = messages
        if self.exc:
            raise self.exc
        return type("Resp", (), {"content": self.content})()


CANDIDATES = ["水电费按用量计算。", "看房需要预约。", "押一付三。"]


def test_scores_parsed_in_order():
    llm = _FakeLLM(content="[9.5, 1.0, 7.2]")
    scores = LLMReranker(llm).rerank("水电费怎么算", CANDIDATES)
    assert scores == [9.5, 1.0, 7.2]
    assert llm.calls == 1


def test_prompt_contains_query_and_numbered_candidates():
    llm = _FakeLLM(content="[9, 1, 7]")
    LLMReranker(llm).rerank("水电费怎么算", CANDIDATES)
    user_msg = llm.last_messages[-1]["content"]
    assert "水电费怎么算" in user_msg
    assert "1. 水电费按用量计算。" in user_msg
    assert "3. 押一付三。" in user_msg


def test_extra_text_around_json_accepted():
    llm = _FakeLLM(content="好的，打分结果为 [8, 3, 6]。")
    scores = LLMReranker(llm).rerank("水电费怎么算", CANDIDATES)
    assert scores == [8.0, 3.0, 6.0]


def test_invalid_output_raises():
    llm = _FakeLLM(content="这个问题我无法打分")
    with pytest.raises(RerankUnavailable):
        LLMReranker(llm).rerank("水电费怎么算", CANDIDATES)


def test_wrong_length_raises():
    llm = _FakeLLM(content="[9, 1]")
    with pytest.raises(RerankUnavailable):
        LLMReranker(llm).rerank("水电费怎么算", CANDIDATES)


def test_llm_failure_raises():
    llm = _FakeLLM(exc=RuntimeError("连接超时"))
    with pytest.raises(RerankUnavailable):
        LLMReranker(llm).rerank("水电费怎么算", CANDIDATES)


def test_empty_candidates_short_circuits():
    llm = _FakeLLM(content="[]")
    assert LLMReranker(llm).rerank("水电费怎么算", []) == []
    assert llm.calls == 0
