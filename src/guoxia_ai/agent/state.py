from typing import Annotated, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import add_messages

from ..trace.collector import NULL_TRACE, TraceCollector


def _merge_guard_flags(existing: dict, incoming: dict) -> dict:
    return {**(existing or {}), **(incoming or {})}


class ChatState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    intent: str | None
    params: dict
    query_result: list | None
    retrieved_docs: list | None
    guard_flags: Annotated[dict, _merge_guard_flags]
    path_used: str | None
    answer: str
    sources: list
    memory_summary: str
    loop_rounds: int
    tool_errors: list
    budget_relaxed: bool


def bundle_of(config: RunnableConfig | None):
    if not config:
        return None
    return config.get("configurable", {}).get("bundle")


def trace_of(config: RunnableConfig | None) -> TraceCollector:
    """configurable.trace 注入的采集器；未注入/未启用时返回 NULL_TRACE 替身。"""
    if not config:
        return NULL_TRACE
    return config.get("configurable", {}).get("trace") or NULL_TRACE
