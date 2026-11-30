from langgraph.graph import END, START, StateGraph

from .state import ChatState

MOCK_ANSWER = "您好，我是智能管家小悦（M0 骨架版），正在学习中。"


def generate_node(state: ChatState) -> dict:
    return {"answer": MOCK_ANSWER, "path_used": "mock", "sources": []}


def build_graph():
    graph = StateGraph(ChatState)
    graph.add_node("generate", generate_node)
    graph.add_edge(START, "generate")
    graph.add_edge("generate", END)
    return graph.compile()
