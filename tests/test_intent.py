import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from guoxia_ai.agent.intent import IntentRouter, route_intent_node


class _FakeRouterModel(BaseChatModel):
    def __init__(self, raw: str):
        super().__init__()
        self._raw = raw

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self._raw))]
        )


def _router(raw: str, threshold: float = 0.6) -> IntentRouter:
    return IntentRouter(model=_FakeRouterModel(raw), threshold=threshold)


@pytest.mark.parametrize(
    "intent",
    ["property_query", "building_query", "appointment_query", "faq_query", "chitchat"],
)
def test_route_each_intent(intent):
    result = _router(f'{{"intent": "{intent}", "confidence": 0.9}}').route("测试")
    assert result == {"intent": intent, "confidence": 0.9, "fallback": False}


def test_low_confidence_falls_back_to_retrieval():
    result = _router('{"intent": "property_query", "confidence": 0.3}').route("测试")
    assert result["intent"] == "faq_query"
    assert result["fallback"] is True


def test_unparseable_output_falls_back():
    result = _router("抱歉我无法理解").route("测试")
    assert result["intent"] == "faq_query"
    assert result["fallback"] is True


def test_code_fenced_json_is_parsed():
    result = _router('```json\n{"intent": "property_query", "confidence": 0.8}\n```').route("测试")
    assert result["intent"] == "property_query"


def test_unknown_intent_name_falls_back():
    result = _router('{"intent": "hack", "confidence": 0.99}').route("测试")
    assert result["fallback"] is True


def test_route_intent_node_reads_last_human_message(monkeypatch):
    monkeypatch.setattr(
        "guoxia_ai.agent.intent.IntentRouter",
        lambda: _router('{"intent": "property_query", "confidence": 0.9}'),
    )
    state = {"messages": [("human", "有没有两室一厅")]}
    update = route_intent_node(state)
    assert update["intent"] == "property_query"


class _NeverCalledModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("词表命中时不应调用模型")


def test_glossary_faq_hit_routes_faq_without_model():
    router = IntentRouter(model=_NeverCalledModel())
    result = router.route("有宽带吗")
    assert result == {"intent": "faq_query", "confidence": 1.0, "fallback": False, "glossary": True}


def test_glossary_layout_hit_routes_property_without_model():
    router = IntentRouter(model=_NeverCalledModel())
    result = router.route("那两室的呢")
    assert result == {
        "intent": "property_query",
        "confidence": 1.0,
        "fallback": False,
        "glossary": True,
    }


def test_glossary_faq_hit_wins_over_has_elevator():
    router = IntentRouter(model=_NeverCalledModel())
    result = router.route("搬家要预约电梯吗")
    assert result["intent"] == "faq_query"
    assert result["glossary"] is True


def test_location_question_routes_building_without_model():
    router = IntentRouter(model=_NeverCalledModel())
    result = router.route("云杉苑在哪")
    assert result == {
        "intent": "building_query",
        "confidence": 1.0,
        "fallback": False,
        "location": True,
    }


def test_location_question_address_form_routes_building_without_model():
    router = IntentRouter(model=_NeverCalledModel())
    result = router.route("楼栋地址在哪")
    assert result["intent"] == "building_query"
    assert result["location"] is True


def test_location_faq_word_still_wins_over_location_heuristic():
    router = IntentRouter(model=_NeverCalledModel())
    result = router.route("签约地址在哪")
    assert result["intent"] == "faq_query"
    assert result["glossary"] is True
