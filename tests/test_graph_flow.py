import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from guoxia_ai.agent.graph import GraphBundle, build_graph
from guoxia_ai.agent.guardrails import (
    BUDGET_EXCEEDED_COPY,
    BUILDING_NO_MATCH_COPY,
    CHITCHAT_REFUSAL,
    NO_ANSWER_REFUSAL,
    PROPERTY_NO_MATCH_COPY,
    SERVICE_UNAVAILABLE_COPY,
)
from guoxia_ai.agent.intent import IntentRouter
from guoxia_ai.agent.synthesize import synthesize_node
from guoxia_ai.query.channel import ChannelOutcome

ROWS = [{"id": 1, "title": "阳光两室", "layout": "两室一厅", "area": 60, "rent": 2800,
         "building_name": "二区一巷二栋"}]
DOCS = [{"text": "水电费每月 1 号缴纳", "source": "参考常见问题",
         "metadata": {"type": "faq", "key": "faq:1", "answer": "按用量计算。"}}]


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
        self._rows = rows if rows is not None else ROWS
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
        self.docs = docs if docs is not None else DOCS
        self.calls = 0

    def retrieve(self, query, k=4):
        self.calls += 1
        return list(self.docs)


class _Planner:
    """脚本化 planner：按顺序返回预设响应；响应耗尽后若设 exc 则抛错。"""

    def __init__(self, responses: list[dict], exc: Exception | None = None):
        self.responses = list(responses)
        self.exc = exc
        self.calls = 0
        self.messages_seen: list[list] = []

    def invoke(self, messages):
        self.calls += 1
        self.messages_seen.append(messages)
        if not self.responses and self.exc:
            raise self.exc
        spec = self.responses.pop(0) if self.responses else {"content": "", "tool_calls": []}
        return type("Resp", (), spec)()


class _Synthesizer:
    def __init__(self, content: str | list = "已为您整理如下：阳光两室。", exc: Exception | None = None):
        self.contents = [content] if isinstance(content, str) else list(content)
        self.exc = exc
        self.calls = 0
        self.messages_seen: list[list] = []

    def invoke(self, messages):
        self.calls += 1
        self.messages_seen.append(messages)
        if self.exc:
            raise self.exc
        content = self.contents[0] if len(self.contents) == 1 else self.contents.pop(0)
        return type("Resp", (), {"content": content})()


class _Tracker:
    def __init__(self, allowed: bool | list = True):
        self.allowed = allowed
        self.calls = 0

    async def check(self, *texts):
        self.calls += 1
        if isinstance(self.allowed, list):
            ok = self.allowed.pop(0) if self.allowed else False
        else:
            ok = self.allowed
        return (ok, None) if ok else (False, BUDGET_EXCEEDED_COPY)


def _tool_call(name: str, query: str = "") -> dict:
    return {"name": name, "args": {"query": query}}


def _invoke(bundle, message: str, thread_id: str = "t1"):
    return bundle.graph.ainvoke(
        {"messages": [("user", message)]},
        config={"configurable": {"bundle": bundle, "thread_id": thread_id}},
    )


async def test_loop_multi_round_tools_synthesized():
    planner = _Planner([
        {"content": "", "tool_calls": [_tool_call("query_db")]},
        {"content": "", "tool_calls": [_tool_call("retrieve_kb", "水电费")]},
        {"content": "", "tool_calls": []},
    ])
    synthesizer = _Synthesizer("两室房源：阳光两室；水电费按用量计算。")
    bundle = GraphBundle(
        router=_Router("property_query"), extractor=_Extractor(), planner=planner,
        synthesizer=synthesizer, executor=_Executor(), store=_Store(),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室，水电费怎么算")
    assert planner.calls == 3
    assert result["loop_rounds"] == 3
    assert result["query_result"] == ROWS
    assert result["retrieved_docs"] == DOCS
    assert result["answer"] == "两室房源：阳光两室；水电费按用量计算。"
    assert result["path_used"] == "synthesize"
    assert result["sources"] == [{"label": "房源数据"}, {"label": "参考常见问题"}]


async def test_loop_max_rounds_forces_end_with_evidence():
    planner = _Planner([{"content": "", "tool_calls": [_tool_call("query_db")]}] * 5)
    synthesizer = _Synthesizer()
    bundle = GraphBundle(
        router=_Router("property_query"), extractor=_Extractor(), planner=planner,
        synthesizer=synthesizer, executor=_Executor(), max_rounds=2,
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert planner.calls == 2
    assert result["loop_rounds"] == 2
    assert result["query_result"] == ROWS
    assert result["path_used"] == "synthesize"


async def test_loop_no_evidence_refuses_without_synthesizer():
    planner = _Planner([{"content": "", "tool_calls": [_tool_call("query_db")]}] * 3)
    synthesizer = _Synthesizer()
    bundle = GraphBundle(
        router=_Router("property_query"), extractor=_Extractor(), planner=planner,
        synthesizer=synthesizer, executor=_Executor(rows=[]), max_rounds=2,
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["path_used"] == "refuse"
    assert result["answer"] == NO_ANSWER_REFUSAL
    assert synthesizer.calls == 0
    assert planner.calls == 2


async def test_tool_error_feedback_drives_next_round():
    free_sql = _FreeSql(ChannelOutcome(error="校验未通过: 缺少 LIMIT"))
    planner = _Planner([
        {"content": "", "tool_calls": [_tool_call("query_db")]},
        {"content": "", "tool_calls": [_tool_call("retrieve_kb", "水电费")]},
        {"content": "", "tool_calls": []},
    ])
    bundle = GraphBundle(
        router=_Router("property_query"), extractor=_Extractor(), planner=planner,
        synthesizer=_Synthesizer(), executor=_Executor(rows=[]), free_sql=free_sql,
        store=_Store(),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "水电费怎么算")
    assert free_sql.calls == 1
    assert result["retrieved_docs"] == DOCS
    assert result["path_used"] == "synthesize"
    assert result["tool_errors"] and "校验未通过" in result["tool_errors"][0]
    second_round_messages = planner.messages_seen[1]
    feedback = [m for m in second_round_messages if m.type == "tool"]
    assert any("校验未通过" in m.content for m in feedback)


async def test_planner_crash_with_evidence_still_synthesizes():
    planner = _Planner(
        [{"content": "", "tool_calls": [_tool_call("query_db")]}],
        exc=RuntimeError("模型超时"),
    )
    bundle = GraphBundle(
        router=_Router("property_query"), extractor=_Extractor(), planner=planner,
        synthesizer=_Synthesizer(), executor=_Executor(),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["query_result"] == ROWS
    assert result["path_used"] == "synthesize"


async def test_budget_exhausted_mid_loop_refuses_without_model_calls():
    router = _Router("property_query")
    planner = _Planner([{"content": "", "tool_calls": [_tool_call("query_db")]}])
    bundle = GraphBundle(
        router=router, extractor=_Extractor(), planner=planner,
        synthesizer=_Synthesizer(), executor=_Executor(),
        tracker=_Tracker(allowed=[True, False]),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["path_used"] == "refuse"
    assert result["answer"] == BUDGET_EXCEEDED_COPY
    assert router.calls == 1
    assert planner.calls == 0
    assert bundle.synthesizer.calls == 0


async def test_synthesize_masks_phone():
    planner = _Planner([{"content": "", "tool_calls": [_tool_call("query_db")]},
                        {"content": "", "tool_calls": []}])
    bundle = GraphBundle(
        router=_Router("property_query"), extractor=_Extractor(), planner=planner,
        synthesizer=_Synthesizer("联系管家 13800138000 预约看房"), executor=_Executor(),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["answer"] == "联系管家 138****8000 预约看房"


async def test_synthesize_failure_returns_service_unavailable_copy():
    planner = _Planner([{"content": "", "tool_calls": [_tool_call("query_db")]},
                        {"content": "", "tool_calls": []}])
    bundle = GraphBundle(
        router=_Router("property_query"), extractor=_Extractor(), planner=planner,
        synthesizer=_Synthesizer(exc=RuntimeError("上游不可用")), executor=_Executor(),
        store=_Store(),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["answer"] == SERVICE_UNAVAILABLE_COPY
    assert "阳光两室" not in result["answer"]
    assert result["sources"] == []


async def test_faq_answer_included_in_synthesize_prompt():
    planner = _Planner([{"content": "", "tool_calls": [_tool_call("retrieve_kb", "水电费")]},
                        {"content": "", "tool_calls": []}])
    synthesizer = _Synthesizer()
    bundle = GraphBundle(
        router=_Router("faq_query"), extractor=_Extractor(), planner=planner,
        synthesizer=synthesizer, store=_Store(),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "水电费怎么算")
    assert result["path_used"] == "synthesize"
    prompt = synthesizer.messages_seen[0][-1].content
    assert "按用量计算。" in prompt  # FAQ 答案文本而非仅问题


async def test_chitchat_refused_with_fixed_copy_no_llm():
    planner = _Planner([])
    synthesizer = _Synthesizer()
    bundle = GraphBundle(
        router=_Router("chitchat"), extractor=_Extractor(), planner=planner,
        synthesizer=synthesizer, executor=_Executor(),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "今天天气怎么样")
    assert result["path_used"] == "refuse"
    assert result["answer"] == CHITCHAT_REFUSAL
    assert planner.calls == 0
    assert synthesizer.calls == 0


async def test_budget_exhausted_at_guard_refuses_before_any_llm():
    router = _Router("property_query")
    planner = _Planner([])
    synthesizer = _Synthesizer()
    bundle = GraphBundle(
        router=router, extractor=_Extractor(), planner=planner, synthesizer=synthesizer,
        executor=_Executor(), tracker=_Tracker(allowed=False),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["path_used"] == "refuse"
    assert result["answer"] == BUDGET_EXCEEDED_COPY
    assert router.calls == 0
    assert planner.calls == 0
    assert synthesizer.calls == 0


async def test_free_sql_rows_used_as_evidence():
    rows = [{"id": 2, "title": "test", "layout": "两室一厅", "area": 50, "rent": 2500,
             "building_name": ""}]
    planner = _Planner([{"content": "", "tool_calls": [_tool_call("query_db")]},
                        {"content": "", "tool_calls": []}])
    bundle = GraphBundle(
        router=_Router("property_query"), extractor=_Extractor(), planner=planner,
        synthesizer=_Synthesizer("test 房源 2500 元"), executor=_Executor(rows=[]),
        free_sql=_FreeSql(ChannelOutcome(rows=rows)),
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "找两室")
    assert result["query_result"] == rows
    assert result["path_used"] == "synthesize"


async def test_params_inherit_across_turns_via_checkpointer(tmp_path):
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "ck.db")) as saver:
        extractor = _Extractor({"building": "二区一巷二栋"})
        bundle = GraphBundle(
            router=_Router("property_query"), extractor=extractor,
            planner=_Planner([{"content": "", "tool_calls": [_tool_call("query_db")]},
                              {"content": "", "tool_calls": []}]),
            synthesizer=_Synthesizer(), executor=_Executor(),
        )
        bundle.graph = build_graph(checkpointer=saver)
        first = await _invoke(bundle, "找二区一巷二栋的房子", thread_id="s1")
        assert "阳光两室" in first["answer"]

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "ck.db")) as saver2:
        bundle2 = GraphBundle(
            router=_Router("property_query"), extractor=extractor,
            planner=_Planner([{"content": "", "tool_calls": [_tool_call("query_db")]},
                              {"content": "", "tool_calls": []}]),
            synthesizer=_Synthesizer(), executor=_Executor(),
        )
        bundle2.graph = build_graph(checkpointer=saver2)
        second = await _invoke(bundle2, "那 3000 以内的呢", thread_id="s1")
        assert len(second["messages"]) == 4  # 两轮 human+ai
        assert extractor.last_seen[-1] == {"building": "二区一巷二栋"}
        assert second["params"]["building"] == "二区一巷二栋"


async def test_anaphora_followup_inherits_previous_structured_intent(tmp_path):
    router = _Router("property_query")
    bundle = GraphBundle(
        router=router, extractor=_Extractor(), planner=_Planner([{"content": "", "tool_calls": []}]),
        synthesizer=_Synthesizer(), executor=_Executor(), session_store=None,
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
    bundle = GraphBundle(
        router=router, extractor=_Extractor(), planner=_Planner([{"content": "", "tool_calls": []}]),
        synthesizer=_Synthesizer(), executor=_Executor(),
    )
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
        router=router, extractor=_Extractor(), planner=_Planner([{"content": "", "tool_calls": []}]),
        synthesizer=_Synthesizer(), executor=_Executor(), session_store=None,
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


async def test_property_no_match_uses_conditional_copy():
    """带条件的房源查询无结果：拒答文案说明没找到符合条件的房源而非泛泛的找不到信息。"""
    planner = _Planner([{"content": "", "tool_calls": [_tool_call("query_db")]}] * 3)
    synthesizer = _Synthesizer()
    bundle = GraphBundle(
        router=_Router("property_query"), extractor=_Extractor({"layout": "两室"}),
        planner=planner, synthesizer=synthesizer, executor=_Executor(rows=[]), max_rounds=2,
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "2室 1000以内的房源")
    assert result["path_used"] == "refuse"
    assert result["answer"] == PROPERTY_NO_MATCH_COPY
    assert synthesizer.calls == 0


async def test_building_no_match_uses_conditional_copy():
    planner = _Planner([{"content": "", "tool_calls": [_tool_call("query_db")]}] * 3)
    synthesizer = _Synthesizer()
    bundle = GraphBundle(
        router=_Router("building_query"), extractor=_Extractor({"building": "测试楼"}),
        planner=planner, synthesizer=synthesizer, executor=_Executor(rows=[]), max_rounds=2,
    )
    bundle.graph = build_graph()
    result = await _invoke(bundle, "测试楼在哪里")
    assert result["path_used"] == "refuse"
    assert result["answer"] == BUILDING_NO_MATCH_COPY
    assert synthesizer.calls == 0


def test_synthesize_retries_when_relaxed_evidence_refused():
    """放宽预算证据下合成器仍输出拒答文案：追加强制指令重试一次并采用第二次答案。"""
    synthesizer = _Synthesizer([NO_ANSWER_REFUSAL, "暂时没有 1000 以内的两室，放宽后最接近的是阳光两室 2800 元。"])
    bundle = GraphBundle(synthesizer=synthesizer)
    state = {
        "messages": [("user", "2室 1000以内的房源")],
        "intent": "property_query",
        "params": {"layout": "两室", "rent_max": 1000.0},
        "query_result": ROWS,
        "budget_relaxed": True,
    }
    result = synthesize_node(state, config={"configurable": {"bundle": bundle}})
    assert synthesizer.calls == 2
    assert "阳光两室" in result["answer"]
    assert NO_ANSWER_REFUSAL not in result["answer"]
    assert "系统强制指令" in synthesizer.messages_seen[1][-1].content
    assert result["sources"] == [{"label": "房源数据"}]


def test_synthesize_single_call_without_relaxed_flag():
    """非放宽场景拒答不重试，保持单次调用。"""
    synthesizer = _Synthesizer(NO_ANSWER_REFUSAL)
    bundle = GraphBundle(synthesizer=synthesizer)
    state = {
        "messages": [("user", "有湖景房吗")],
        "intent": "property_query",
        "params": {},
        "retrieved_docs": DOCS,
    }
    result = synthesize_node(state, config={"configurable": {"bundle": bundle}})
    assert synthesizer.calls == 1
    assert result["answer"] == NO_ANSWER_REFUSAL


def test_synthesize_empty_rows_with_params_uses_conditional_copy():
    """结构化查询查无行且合成器拒答：房源/楼栋换条件感知文案替代泛化拒答。"""
    property_synth = _Synthesizer(NO_ANSWER_REFUSAL)
    result = synthesize_node(
        {
            "messages": [("user", "三室一厅的房源")],
            "intent": "property_query",
            "params": {"layout": "三室"},
            "retrieved_docs": DOCS,
        },
        config={"configurable": {"bundle": GraphBundle(synthesizer=property_synth)}},
    )
    assert result["answer"] == PROPERTY_NO_MATCH_COPY
    assert property_synth.calls == 1

    building_synth = _Synthesizer(NO_ANSWER_REFUSAL)
    result = synthesize_node(
        {
            "messages": [("user", "测试楼在哪里")],
            "intent": "building_query",
            "params": {"building": "测试楼"},
            "retrieved_docs": DOCS,
        },
        config={"configurable": {"bundle": GraphBundle(synthesizer=building_synth)}},
    )
    assert result["answer"] == BUILDING_NO_MATCH_COPY
    assert building_synth.calls == 1
