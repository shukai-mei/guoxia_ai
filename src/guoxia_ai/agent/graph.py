"""Agent 主图：护栏 → 意图路由 → 模板查询 → 自由 SQL → 检索兜底 → 拒答转人工。

降级链：模板空结果 → 自由 SQL（开关/校验墙/自纠一次）→ 知识检索（阈值）→ 固定拒答。
工具结果只存 state，不进入 messages 通道，天然不进下轮模型上下文。
业务对象经 configurable.bundle 注入，测试可整体替换为 fake。
"""

import json
import logging
from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from ..config import settings
from ..query.channel import FreeSqlChannel
from ..query.executor import QueryExecutor
from ..query.sqllog import QueryLogger
from ..query.templates import build_building_query, build_property_query, relaxable
from .guardrails import (
    BUDGET_EXCEEDED_COPY,
    CHITCHAT_REFUSAL,
    NO_ANSWER_REFUSAL,
    TURN_TOO_LONG_COPY,
    BudgetTracker,
    estimate_tokens,
    mask_phone,
)
from .intent import IntentRouter, _last_user_text
from .memory import MemoryManager, SessionStore
from .params import ParamExtractor, merge_params
from .state import ChatState

logger = logging.getLogger(__name__)

DISPLAY_ROW_LIMIT = 5

# 多轮指代词：命中且上一轮为结构化查询时沿用上一轮意图，避免"那/别的"类追问被 LLM 误分类
_ANAPHORA_MARKERS = ("那", "别的", "换成", "还是", "再帮", "其他", "另外", "同样")


@dataclass
class GraphBundle:
    router: IntentRouter | None = None
    extractor: ParamExtractor | None = None
    executor: QueryExecutor | None = None
    free_sql: FreeSqlChannel | None = None
    store: object | None = None
    tracker: BudgetTracker | None = None
    memory: MemoryManager | None = None
    logger: QueryLogger | None = None
    session_store: SessionStore | None = None
    single_turn_token_cap: int = 4000
    graph: object | None = None


def _bundle(config: dict | None) -> GraphBundle | None:
    if not config:
        return None
    return config.get("configurable", {}).get("bundle")


async def guard_input_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    """预算与单轮 token 上限检查（先于任何模型调用）；输入脱敏由路由层在落盘前完成。"""
    bundle = _bundle(config)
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
    bundle = _bundle(config)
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
        else:
            result = router.route(message)
    logger.info(
        "intent=%s confidence=%.2f fallback=%s",
        result["intent"], result["confidence"], result["fallback"],
    )
    return {"intent": result["intent"], "guard_flags": {"intent_fallback": result["fallback"]}}


def extract_params_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    bundle = _bundle(config)
    extractor = (
        bundle.extractor if bundle is not None and bundle.extractor else ParamExtractor()
    )
    message = _last_user_text(state)
    last = state.get("params") or {}
    merged = merge_params(last, extractor.extract(message, last))
    logger.info("params merged: %s", merged)
    return {"params": merged}


async def template_query_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    """模板通道：参数化查询 + 空结果放宽一次；返回 rows/query_result 供条件边判断。"""
    bundle = _bundle(config)
    intent = state.get("intent")
    params = state.get("params") or {}
    if bundle is None or bundle.executor is None:
        return {"query_result": [], "path_used": "template"}
    query = (
        build_building_query(params)
        if intent == "building_query"
        else build_property_query(params)
    )
    rows = await bundle.executor.execute(query.sql, query.params)
    if not rows and intent == "property_query" and relaxable(params):
        relaxed = build_property_query(params, relax_budget=True)
        rows = await bundle.executor.execute(relaxed.sql, relaxed.params)
    await _log_query(bundle, state, config, path="template", sql=query.sql,
                     execution_ok=True, rows=rows)
    return {"query_result": rows, "path_used": "template", "sources": []}


async def free_sql_query_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    """自由 SQL 通道；未启用/未配置时直接降级（rows=None → 检索兜底）。"""
    bundle = _bundle(config)
    if bundle is None or bundle.free_sql is None:
        return {"guard_flags": {"free_sql_disabled": True}}
    thread_id = (config or {}).get("configurable", {}).get("thread_id", "")
    outcome = await bundle.free_sql.run(
        question=_last_user_text(state),
        context=json.dumps(state.get("params") or {}, ensure_ascii=False),
        session_id=thread_id,
        intent=state.get("intent"),
    )
    if outcome.rows is None:
        flags = {"free_sql_degraded": outcome.error or "no rows"}
        if outcome.injection:
            flags["free_sql_injection"] = True
        return {"guard_flags": flags}
    return {"query_result": outcome.rows, "path_used": "free_sql", "sources": []}


def retrieve_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    bundle = _bundle(config)
    docs: list[dict] = []
    if bundle is not None and bundle.store is not None:
        docs = bundle.store.retrieve(_last_user_text(state), k=4)
    return {
        "retrieved_docs": docs,
        "path_used": "retrieval",
        "sources": [{"label": d["source"]} for d in docs],
    }


def answer_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    """按路径组装回答：查询结果/检索片段确定性格式化，无依据不编造。"""
    intent = state.get("intent") or "faq_query"
    rows = state.get("query_result")
    docs = state.get("retrieved_docs")
    if rows:
        answer = _format_rows(rows, intent)
        sources = []
    elif docs:
        answer = _format_docs(docs)
        sources = state.get("sources") or []
    else:
        return refuse_node(state, config)
    answer = mask_phone(answer)
    return {"answer": answer, "sources": sources, "messages": [("ai", answer)]}


def refuse_node(state: ChatState, config: RunnableConfig | None = None) -> dict:
    flags = state.get("guard_flags") or {}
    reason = flags.get("refuse_reason")
    intent = state.get("intent")
    if reason == "budget":
        copy = BUDGET_EXCEEDED_COPY
    elif reason == "turn_too_long":
        copy = TURN_TOO_LONG_COPY
    elif intent == "chitchat":
        copy = CHITCHAT_REFUSAL
    else:
        copy = NO_ANSWER_REFUSAL
    return {"answer": copy, "path_used": "refuse", "sources": [], "messages": [("ai", copy)]}


def _format_rows(rows: list[dict], intent: str) -> str:
    shown = rows[:DISPLAY_ROW_LIMIT]
    if intent == "building_query":
        lines = [
            "，".join(
                part for part in (
                    f"{row.get('name', '')}（地址：{row.get('address', '')}）",
                    f"电梯：{'有' if row.get('has_elevator') else '无'}",
                    f"自助看房：{'支持' if row.get('self_open_supported') else '需管家带看'}",
                    f"管家：{row.get('housekeeper_name')}" if row.get("housekeeper_name") else "",
                ) if part
            )
            for row in shown
        ]
    else:
        lines = [
            f"{row.get('title', '')}｜{row.get('layout', '')}｜{row.get('area', '')}㎡｜"
            f"{row.get('rent', '')}元/月｜{row.get('building_name', '')}"
            for row in shown
        ]
    body = "\n".join(f"{i + 1}. {line}" for i, line in enumerate(lines))
    tail = f"\n（仅展示前 {DISPLAY_ROW_LIMIT} 条）" if len(rows) > DISPLAY_ROW_LIMIT else ""
    return f"为您找到 {len(rows)} 条结果：\n{body}{tail}"


def _format_docs(docs: list[dict]) -> str:
    lines = [doc["text"] for doc in docs]
    return "\n\n".join(lines)


async def _log_query(bundle, state, config, path, sql, execution_ok, rows) -> None:
    if bundle.logger is None:
        return
    try:
        await bundle.logger.log(
            session_id=(config or {}).get("configurable", {}).get("thread_id", ""),
            question=_last_user_text(state),
            intent=state.get("intent"),
            path=path,
            sql=sql,
            validation_ok=True,
            execution_ok=execution_ok,
            result_count=len(rows),
        )
    except Exception:
        logger.warning("查询日志写入失败", exc_info=True)


def _after_guard(state: ChatState) -> str:
    return "refuse" if (state.get("guard_flags") or {}).get("refuse_reason") else "route"


def _after_route(state: ChatState) -> str:
    intent = state.get("intent")
    if intent == "chitchat":
        return "refuse"
    if intent in ("property_query", "building_query"):
        return "extract_params"
    return "retrieve"


def _has_rows(state: ChatState) -> str:
    return "answer" if state.get("query_result") else "fallthrough"


def _has_docs(state: ChatState) -> str:
    return "answer" if state.get("retrieved_docs") else "refuse"


def build_graph(checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("guard_input", guard_input_node)
    graph.add_node("route", route_node)
    graph.add_node("extract_params", extract_params_node)
    graph.add_node("template_query", template_query_node)
    graph.add_node("free_sql_query", free_sql_query_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("refuse", refuse_node)

    graph.add_edge(START, "guard_input")
    graph.add_conditional_edges("guard_input", _after_guard, {"route": "route", "refuse": "refuse"})
    graph.add_conditional_edges(
        "route",
        _after_route,
        {"refuse": "refuse", "extract_params": "extract_params", "retrieve": "retrieve"},
    )
    graph.add_edge("extract_params", "template_query")
    graph.add_conditional_edges(
        "template_query", _has_rows, {"answer": "answer", "fallthrough": "free_sql_query"}
    )
    graph.add_conditional_edges(
        "free_sql_query", _has_rows, {"answer": "answer", "fallthrough": "retrieve"}
    )
    graph.add_conditional_edges("retrieve", _has_docs, {"answer": "answer", "refuse": "refuse"})
    graph.add_edge("answer", END)
    graph.add_edge("refuse", END)
    return graph.compile(checkpointer=checkpointer)
