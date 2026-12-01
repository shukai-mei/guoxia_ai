import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from guoxia_ai.agent.graph import GraphBundle, build_graph
from guoxia_ai.agent.guardrails import BUDGET_EXCEEDED_COPY, CHITCHAT_REFUSAL, NO_ANSWER_REFUSAL
from guoxia_ai.agent.intent import IntentRouter
from guoxia_ai.query.channel import ChannelOutcome


class _Router:
    def __init__(self, intent: str):
        self.intent = intent
        self.calls = 0

    def glossary_intent(self, message: str) -> dict | None:
        return None

    def route(self, message: str) -> dict:
        self.calls += 1
        return {"intent": self.intent, "confidence": 0.9, "fallback": False}


class _Extractor:
    def __init__(self, extracted: dict | None = None):
        self.extracted = extracted or {}
        self.last_seen: list[dict] = []

    def extract(self, message: str, last_params: dict) -> dict:
        self.last_seen.append(dict(last_params))
        return dict(self.extracted)


class _Executor:
    def __init__(self, rows: list | None = None):
        self._rows = rows if rows is not None else [{"id": 1, "title": "阳光两室", "layout": "两室一厅",
                                                    "area": 60, "rent": 2800, "building_name": "二区一巷二栋"}]
        self.calls = 0

    async def execute(self, sql, params=(), timeout=None):
        self.calls += 1
        return list(self._rows)


class _FreeSql:
    def __init__(self, outcome: ChannelOutcome):
        self.outcome = outcome
        self.calls = 0

    async def run(self, question, context="", session_id="", intent=None):
        self.calls += 1
        return self.outcome


class _Store:
    def __init__(self, docs: list | None = None):
        self.docs = docs if docs is not None else [{"text": "水电费每月 1 号缴纳", "source": "参考常见问题"}]
        self.calls = 0

    def retrieve(self, query, k=4):
        self.calls += 1
        return list(self.docs)


class _Tracker:
    def __init__(self, allowed: bool = True):
        self.allowed = allowed
        self.calls = 0

    async def check(self, *texts):
        self.calls += 1
        return (self.allowed, None) if self.allowed else (False, BUDGET_EXCEEDED_COPY)


def _invoke(bundle, message: str, thread_id: str = "t1"):
    return bundle.graph.ainvoke(
        {"messages": [("user", message)]},
        config={"configurable": {"bundle": bundle, "thread_id": thread_id}},
    )


async def test_template_path_answers_with_rows():
    bundle = GraphBundle(router=_Router("property_query"), extractor=_Extractor(), executor=_Executor())
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["path_used"] == "template"
    assert "阳光两室" in result["answer"]
    assert result["sources"] == []


async def test_free_sql_fallback_after_empty_template():
    rows = [{"id": 2, "title": "test", "layout": "两室一厅", "area": 50, "rent": 2500, "building_name": ""}]
    bundle = GraphBundle(
        router=_Router("property_query"),
        extractor=_Extractor(),
        executor=_Executor(rows=[]),
        free_sql=_FreeSql(ChannelOutcome(rows=rows)),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["path_used"] == "free_sql"
    assert "test" in result["answer"]


async def test_retrieval_fallback_after_free_sql_degraded():
    bundle = GraphBundle(
        router=_Router("property_query"),
        extractor=_Extractor(),
        executor=_Executor(rows=[]),
        free_sql=_FreeSql(ChannelOutcome(error="校验未通过")),
        store=_Store(),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["path_used"] == "retrieval"
    assert "水电费" in result["answer"]
    assert result["sources"][0]["label"] == "参考常见问题"


async def test_refusal_when_all_channels_empty():
    bundle = GraphBundle(
        router=_Router("property_query"),
        extractor=_Extractor(),
        executor=_Executor(rows=[]),
        free_sql=_FreeSql(ChannelOutcome(error="校验未通过")),
        store=_Store(docs=[]),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["path_used"] == "refuse"
    assert result["answer"] == NO_ANSWER_REFUSAL


async def test_free_sql_disabled_skips_channel():
    bundle = GraphBundle(
        router=_Router("property_query"),
        extractor=_Extractor(),
        executor=_Executor(rows=[]),
        free_sql=None,
        store=_Store(),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["path_used"] == "retrieval"
    assert result["guard_flags"].get("free_sql_disabled") is True


async def test_chitchat_refused_with_fixed_copy():
    router = _Router("chitchat")
    bundle = GraphBundle(router=router, extractor=_Extractor(), executor=_Executor())
    bundle.graph = build_graph()
    result = await _invoke(bundle, "今天天气怎么样")
    assert result["path_used"] == "refuse"
    assert result["answer"] == CHITCHAT_REFUSAL


async def test_budget_exhausted_refuses_before_model_calls():
    router = _Router("property_query")
    bundle = GraphBundle(router=router, extractor=_Extractor(), executor=_Executor(), tracker=_Tracker(allowed=False))
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["path_used"] == "refuse"
    assert result["answer"] == BUDGET_EXCEEDED_COPY
    assert router.calls == 0


async def test_params_inherit_across_turns_via_checkpointer(tmp_path):
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "ck.db")) as saver:
        extractor = _Extractor({"building": "二区一巷二栋"})
        bundle = GraphBundle(router=_Router("property_query"), extractor=extractor, executor=_Executor())
        bundle.graph = build_graph(checkpointer=saver)

        first = await _invoke(bundle, "找二区一巷二栋的房子", thread_id="s1")
        assert "阳光两室" in first["answer"]

    # 模拟服务重启：同一数据库新建 saver 与图
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "ck.db")) as saver2:
        bundle2 = GraphBundle(router=_Router("property_query"), extractor=extractor, executor=_Executor())
        bundle2.graph = build_graph(checkpointer=saver2)
        second = await _invoke(bundle2, "那 3000 以内的呢", thread_id="s1")
        assert len(second["messages"]) == 4  # 两轮 human+ai
        assert extractor.last_seen[-1] == {"building": "二区一巷二栋"}  # 上一轮结构化参数被继承
        assert second["params"]["building"] == "二区一巷二栋"


async def test_anaphora_followup_inherits_previous_structured_intent(tmp_path):
    """多轮追问（"别的"）沿袭上一轮 property_query，路由模型不被调用。"""
    router = _Router("property_query")
    bundle = GraphBundle(
        router=router,
        extractor=_Extractor(),
        executor=_Executor(),
        session_store=None,
    )
    saver_cm = AsyncSqliteSaver.from_conn_string(str(tmp_path / "c.db"))
    saver = await saver_cm.__aenter__()
    bundle.graph = build_graph(checkpointer=saver)
    config = {"configurable": {"bundle": bundle, "thread_id": "ana"}}
    await bundle.graph.ainvoke({"messages": [("user", "找两室一厅")]}, config=config)
    result = await bundle.graph.ainvoke({"messages": [("user", "再帮我看看别的楼栋的房子")]}, config=config)
    assert result["intent"] == "property_query"
    assert router.calls == 1
    await saver_cm.__aexit__(None, None, None)


async def test_plain_message_still_uses_router():
    router = _Router("building_query")
    bundle = GraphBundle(router=router, extractor=_Extractor(), executor=_Executor())
    bundle.graph = build_graph()
    result = await _invoke(bundle, "有哪些楼栋")
    assert result["intent"] == "building_query"
    assert router.calls == 1


class _GlossaryRouter(_Router):
    """词表走真实硬分类，模型路由仍为 fake。"""

    def glossary_intent(self, message: str) -> dict | None:
        return IntentRouter.glossary_intent(message)


async def test_glossary_beats_anaphora_inheritance(tmp_path):
    """上一轮楼栋查询 + 本轮含户型词的指代追问，须词表优先落房源查询。"""
    router = _GlossaryRouter("building_query")
    bundle = GraphBundle(
        router=router,
        extractor=_Extractor(),
        executor=_Executor(),
        session_store=None,
    )
    saver_cm = AsyncSqliteSaver.from_conn_string(str(tmp_path / "c.db"))
    saver = await saver_cm.__aenter__()
    bundle.graph = build_graph(checkpointer=saver)
    config = {"configurable": {"bundle": bundle, "thread_id": "prec"}}
    first = await bundle.graph.ainvoke({"messages": [("user", "有哪些楼栋")]}, config=config)
    assert first["intent"] == "building_query"
    result = await bundle.graph.ainvoke({"messages": [("user", "那两室的呢")]}, config=config)
    assert result["intent"] == "property_query"
    assert router.calls == 1
    await saver_cm.__aexit__(None, None, None)
