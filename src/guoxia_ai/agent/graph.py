"""Agent 主图：护栏 → 意图路由 → 参数抽取 → agent loop → 统一 LLM 合成输出。

前段确定性链（词表硬分类/指代继承/参数继承）不纳入循环；循环段由 planner LLM 决定
调用 query_db/retrieve_kb 工具，证据累积进 state；合成段是唯一对外输出 LLM 角色。
chitchat/预算/超限/无依据走固定文案拒答，不经过 LLM。
业务对象经 configurable.bundle 注入，测试可整体替换为 fake。
"""

import logging

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from ..query.channel import FreeSqlChannel
from ..query.executor import QueryExecutor
from ..query.sqllog import QueryLogger
from .guardrails import (
    BUDGET_EXCEEDED_COPY,
    BUILDING_NO_MATCH_COPY,
    CHITCHAT_REFUSAL,
    NO_ANSWER_REFUSAL,
    PROPERTY_NO_MATCH_COPY,
    TURN_TOO_LONG_COPY,
    BudgetTracker,
    estimate_tokens,
)
from .intent import IntentRouter, _last_user_text
from .loop import agent_loop_node
from .memory import MemoryManager, SessionStore
from .params import ParamExtractor, merge_params
from .state import ChatState, bundle_of, trace_of
from .synthesize import synthesize_node

logger = logging.getLogger(__name__)

# 多轮指代词：命中且上一轮为结构化查询时沿用上一轮意图，避免"那/别的"类追问被 LLM 误分类
_ANAPHORA_MARKERS = ("那", "别的", "换成", "还是", "再帮", "其他", "另外", "同样")


class GraphBundle:
    def __init__(
        self,
        router: IntentRouter | None = None,
        extractor: ParamExtractor | None = None,
        planner: object | None = None,
        synthesizer: object | None = None,
        executor: QueryExecutor | None = None,
        free_sql: FreeSqlChannel | None = None,
        store: object | None = None,
        tracker: BudgetTracker | None = None,
        memory: MemoryManager | None = None,
        logger: QueryLogger | None = None,
        session_store: SessionStore | None = None,
        trace_store: object | None = None,
        single_turn_token_cap: int = 4000,
        max_rounds: int | None = None,
        graph: object | None = None,
    ):
        self.router = router
        self.extractor = extractor
        self.planner = planner
        self.synthesizer = synthesizer
        self.executor = executor
        self.free_sql = free_sql
        self.store = store
        self.tracker = tracker
        self.memory = memory
        self.logger = logger
        self.session_store = session_store
        self.trace_store = trace_store
        self.single_turn_token_cap = single_turn_token_cap
        self.max_rounds = max_rounds
        self.graph = graph


async def guard_input_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    """预算与单轮 token 上限检查（先于任何模型调用）；输入脱敏由路由层在落盘前完成。"""
    trace = trace_of(config)
    with trace.node("guard_input"):
        bundle = bundle_of(config)
        message = _last_user_text(state)
        flags: dict = {}
        if bundle is not None and bundle.tracker is not None:
            allowed, _ = await bundle.tracker.check(message)
            if not allowed:
                flags["refuse_reason"] = "budget"
        if bundle is not None and not flags:
            recent = state.get("messages", [])[-20:]
            history_tokens = sum(
                estimate_tokens(str(getattr(m, "content", ""))) for m in recent
            )
            if history_tokens + estimate_tokens(message) > bundle.single_turn_token_cap:
                flags["refuse_reason"] = "turn_too_long"
        return {"guard_flags": flags}


def route_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    trace = trace_of(config)
    with trace.node("route"):
        bundle = bundle_of(config)
        router = bundle.router if bundle is not None and bundle.router else IntentRouter()
        message = _last_user_text(state)
        previous = state.get("intent")
        # 优先级：词表硬分类 > 多轮指代继承 > 模型路由。
        # 词表必须先于继承：如"那两室的呢"含户型词，即使上一轮是楼栋查询也须落房源查询。
        result = router.glossary_intent(message)
        if result is None:
            if previous in ("property_query", "building_query") and any(
                marker in message for marker in _ANAPHORA_MARKERS
            ):
                # 多轮追问沿袭上一轮结构化查询意图（路由只看本轮消息，指代词无法独立分类）
                result = {"intent": previous, "confidence": 1.0, "fallback": False, "anaphora": True}
            elif isinstance(router, IntentRouter):
                result = router.route(message, trace=trace)
            else:
                result = router.route(message)
        logger.info(
            "intent=%s confidence=%.2f fallback=%s",
            result["intent"], result["confidence"], result["fallback"],
        )
        return {"intent": result["intent"], "guard_flags": {"intent_fallback": result["fallback"]}}


def extract_params_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    trace = trace_of(config)
    with trace.node("extract_params"):
        bundle = bundle_of(config)
        extractor = (
            bundle.extractor if bundle is not None and bundle.extractor else ParamExtractor()
        )
        message = _last_user_text(state)
        last = state.get("params") or {}
        merged = merge_params(last, extractor.extract(message, last))
        logger.info("params merged: %s", merged)
        return {"params": merged}


def refuse_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    trace = trace_of(config)
    with trace.node("refuse") as span:
        flags = state.get("guard_flags") or {}
        reason = flags.get("refuse_reason")
        intent = state.get("intent")
        if reason == "budget":
            copy = BUDGET_EXCEEDED_COPY
        elif reason == "turn_too_long":
            copy = TURN_TOO_LONG_COPY
        elif intent == "chitchat":
            copy = CHITCHAT_REFUSAL
        elif intent == "property_query" and state.get("params"):
            # 结构化查询无结果：带条件的拒答更贴近用户意图，方便调整条件重试
            copy = PROPERTY_NO_MATCH_COPY
        elif intent == "building_query" and state.get("params"):
            copy = BUILDING_NO_MATCH_COPY
        else:
            copy = NO_ANSWER_REFUSAL
        span["refuse_reason"] = reason or intent
        return {"answer": copy, "path_used": "refuse", "sources": [], "messages": [("ai", copy)]}


def _after_guard(state: ChatState) -> str:
    return "refuse" if (state.get("guard_flags") or {}).get("refuse_reason") else "route"


def _after_route(state: ChatState) -> str:
    return "refuse" if state.get("intent") == "chitchat" else "extract_params"


def _after_loop(state: ChatState) -> str:
    flags = state.get("guard_flags") or {}
    if flags.get("refuse_reason"):
        return "refuse"
    if state.get("query_result") or state.get("retrieved_docs"):
        return "synthesize"
    return "refuse"


def build_graph(checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("guard_input", guard_input_node)
    graph.add_node("route", route_node)
    graph.add_node("extract_params", extract_params_node)
    graph.add_node("agent_loop", agent_loop_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("refuse", refuse_node)

    graph.add_edge(START, "guard_input")
    graph.add_conditional_edges("guard_input", _after_guard, {"route": "route", "refuse": "refuse"})
    graph.add_conditional_edges(
        "route",
        _after_route,
        {"refuse": "refuse", "extract_params": "extract_params"},
    )
    graph.add_edge("extract_params", "agent_loop")
    graph.add_conditional_edges(
        "agent_loop", _after_loop, {"synthesize": "synthesize", "refuse": "refuse"}
    )
    graph.add_edge("synthesize", END)
    graph.add_edge("refuse", END)
    return graph.compile(checkpointer=checkpointer)
