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


def test_reset_without_new_conditions_is_forced_false():
    # "重新推荐一下"：LLM 误判 reset=true 且无新条件 → 守卫保留上轮参数
    extracted = _extract(
        '{"reset": true, "reset_keys": []}', "重新推荐一下",
        {"building": "二区一巷二栋", "layout": "两室"},
    )
    assert extracted["reset"] is False
    assert merge_params({"building": "二区一巷二栋", "layout": "两室"}, extracted) == {
        "building": "二区一巷二栋",
        "layout": "两室",
    }


def test_reset_keys_building_kept_when_no_new_conditions():
    # "换个楼栋重新找"：无新条件，守卫只压掉 reset，reset_keys 仍清空楼栋、保留其余
    extracted = _extract(
        '{"reset": true, "reset_keys": ["building"]}', "换个楼栋重新找",
        {"building": "二区一巷二栋", "layout": "两室", "rent_max": 2000.0},
    )
    assert extracted["reset"] is False
    assert extracted["reset_keys"] == ["building"]
    assert merge_params(
        {"building": "二区一巷二栋", "layout": "两室", "rent_max": 2000.0}, extracted
    ) == {"layout": "两室", "rent_max": 2000.0}


def test_reset_with_new_condition_stays_true():
    # "全部重来，找一室"：带新条件，reset 生效只保留新条件
    extracted = _extract(
        '{"reset": true, "reset_keys": [], "layout": "一室"}', "全部重来找一室",
        {"building": "二区一巷二栋", "layout": "两室"},
    )
    assert extracted["reset"] is True
    assert merge_params({"building": "二区一巷二栋", "layout": "两室"}, extracted) == {
        "layout": "一室"
    }


def test_budget_rule_below_sets_rent_max_even_if_llm_misses():
    # "500 以下的房子"：LLM 漏抽 rent_max 时机械兜底，放宽链路依赖该参数
    extracted = _extract('{"reset": false, "reset_keys": []}', "有没有 500 以下的房子")
    assert extracted["rent_max"] == 500.0


def test_budget_rule_above_sets_rent_min():
    extracted = _extract('{"reset": false, "reset_keys": []}', "预算 5000 以上的房子")
    assert extracted["rent_min"] == 5000.0


def test_budget_rule_以内_within_sets_rent_max():
    extracted = _extract('{"reset": false, "reset_keys": []}', "2000 以内带电梯的一室")
    assert extracted["rent_max"] == 2000.0


def test_budget_rule_ignores_area_and_time_phrases():
    # 面积/时长数字不套预算规则："60 平以上"与"30分钟以内"都不产生租金条件
    extracted = _extract('{"reset": false, "reset_keys": []}', "面积 60 平以上的两室")
    assert extracted.get("rent_min") is None
    assert extracted.get("rent_max") is None
    extracted = _extract('{"reset": false, "reset_keys": []}', "30分钟以内的房子")
    assert extracted.get("rent_min") is None
    assert extracted.get("rent_max") is None
