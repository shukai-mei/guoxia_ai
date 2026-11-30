from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class ChatState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    intent: str | None
    params: dict
    query_result: list | None
    retrieved_docs: list | None
    guard_flags: dict
    path_used: str | None
    answer: str
    sources: list
