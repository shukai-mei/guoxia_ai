from typing import Annotated, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import add_messages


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
