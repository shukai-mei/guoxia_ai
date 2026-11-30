import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from guoxia_ai.agent.params import ParamExtractor, merge_params


class _FakeModel(BaseChatModel):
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


def _extract(raw: str, message: str, last: dict | None = None) -> dict:
    return ParamExtractor(model=_FakeModel(raw)).extract(message, last or {})


def test_merge_inherits_missing_keys():
    last = {"building": "二区一巷二栋", "layout": "两室"}
    extracted = {"rent_max": 2000.0, "reset": False, "reset_keys": []}
    assert merge_params(last, extracted) == {
        "building": "二区一巷二栋",
        "layout": "两室",
        "rent_max": 2000.0,
    }


def test_merge_overwrites_layout():
    last = {"building": "二区一巷二栋", "layout": "两室", "rent_max": 2000.0}
    extracted = {"layout": "三室", "reset": False, "reset_keys": []}
    assert merge_params(last, extracted) == {
        "building": "二区一巷二栋",
        "layout": "三室",
        "rent_max": 2000.0,
    }


def test_merge_reset_keys_drops_building():
    last = {"building": "二区一巷二栋", "layout": "两室", "rent_max": 2000.0}
    extracted = {"reset": False, "reset_keys": ["building"]}
    assert merge_params(last, extracted) == {"layout": "两室", "rent_max": 2000.0}


def test_merge_full_reset_clears_all():
    last = {"building": "二区一巷二栋", "layout": "两室", "rent_max": 2000.0}
    extracted = {"reset": True, "reset_keys": [], "layout": "一室"}
    assert merge_params(last, extracted) == {"layout": "一室"}


def test_extract_then_merge_rent_followup():
    # "那 2000 以内的呢"：只抽 rent_max，其余继承
    extracted = _extract(
        '{"rent_max": 2000, "reset": false, "reset_keys": []}', "那 2000 以内的呢"
    )
    merged = merge_params({"building": "二区一巷二栋", "layout": "两室"}, extracted)
    assert merged == {"building": "二区一巷二栋", "layout": "两室", "rent_max": 2000.0}


def test_extract_glossary_normalizes_layout_even_if_llm_misses():
    # "换成三室"：即使 LLM 未抽 layout，词表机械归一兜底
    extracted = _extract('{"reset": false, "reset_keys": []}', "换成三室")
    assert extracted["layout"] == "三室"


def test_extract_glossary_self_open():
    extracted = _extract('{"reset": false, "reset_keys": []}', "要自助看房的")
    assert extracted["self_open_only"] is True


def test_extract_unparseable_returns_empty_but_keeps_glossary():
    extracted = _extract("解析失败", "两室一厅")
    assert extracted["layout"] == "两室"
    assert extracted["reset"] is False
