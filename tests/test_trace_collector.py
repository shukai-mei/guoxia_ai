from guoxia_ai.trace.collector import (
    NULL_TRACE,
    TraceCollector,
    serialize_messages,
    usage_of,
)


def _resp(usage=None):
    return type("Resp", (), {"content": "答案", "usage_metadata": usage})()


def test_node_span_records_elapsed_and_attrs():
    collector = TraceCollector("t1", "s1", turn_index=3)
    with collector.node("guard_input") as span:
        span["refuse_reason"] = "budget"
    assert collector._nodes[0]["name"] == "guard_input"
    assert collector._nodes[0]["elapsed_ms"] is not None
    assert collector._nodes[0]["started_at"]
    assert collector._nodes[0]["refuse_reason"] == "budget"


def test_llm_and_tool_spans_nest_under_node():
    collector = TraceCollector("t1", "s1")
    with collector.node("agent_loop"):
        with collector.node("round_1"):
            with collector.llm("planner", "deepseek-chat", [{"role": "system", "content": "p"}]) as llm_span:
                llm_span["completion"] = "call tool"
                llm_span["usage"] = {"input_tokens": 10, "output_tokens": 5}
            with collector.tool("retrieve_kb", {"query": "退租"}) as tool_span:
                tool_span["output"] = {"ok": True, "docs": []}
    root = collector._nodes[0]
    assert root["name"] == "agent_loop"
    round_span = root["children"][0]
    assert round_span["name"] == "round_1"
    assert [c["kind"] for c in round_span["children"]] == ["llm", "tool"]
    assert round_span["children"][0]["usage"]["input_tokens"] == 10


def test_finish_computes_summary_metrics():
    collector = TraceCollector("t1", "s1", turn_index=1)
    with collector.node("synthesize"):
        with collector.llm("synthesizer", "deepseek-chat", []) as span:
            span["completion"] = "回答"
            span["usage"] = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
    payload = collector.finish(
        path_used="synthesize", loop_rounds=2, tool_errors=["err"], budget_relaxed=True,
        guard_flags={"intent_fallback": True},
    )
    assert payload["trace_id"] == "t1"
    assert payload["session_id"] == "s1"
    assert payload["path_used"] == "synthesize"
    summary = payload["summary"]
    assert summary["loop_rounds"] == 2
    assert summary["tool_errors"] == ["err"]
    assert summary["budget_relaxed"] is True
    assert summary["total_tokens"] == {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
    assert summary["llm_calls"] == 1
    assert summary["tool_calls"] == 0
    assert summary["elapsed_ms"] is not None
    assert summary["guard_flags"] == {"intent_fallback": True}


def test_finish_tolerates_missing_usage():
    collector = TraceCollector("t1", "s1")
    with collector.node("route"):
        with collector.llm("router", "qwen-turbo", []) as span:
            span["completion"] = "{}"
    payload = collector.finish()
    assert payload["summary"]["total_tokens"] is None
    assert payload["summary"]["llm_calls"] == 1


def test_usage_of_returns_none_when_missing():
    assert usage_of(_resp()) is None
    assert usage_of(_resp({"input_tokens": 1, "output_tokens": 2, "total_tokens": 3})) == {
        "input_tokens": 1, "output_tokens": 2, "total_tokens": 3
    }


def test_serialize_messages_handles_objects_and_dicts():
    from langchain_core.messages import HumanMessage, SystemMessage

    messages = [
        SystemMessage(content="系统"),
        HumanMessage(content="问题"),
        {"role": "assistant", "content": "回答"},
    ]
    assert serialize_messages(messages) == [
        {"role": "system", "content": "系统"},
        {"role": "human", "content": "问题"},
        {"role": "assistant", "content": "回答"},
    ]


def test_null_trace_is_noop_and_span_writable():
    with NULL_TRACE.node("x") as span:
        span["a"] = 1
    with NULL_TRACE.llm("planner", "m", []) as span:
        span["completion"] = "c"
        assert span["completion"] == "c"
    with NULL_TRACE.tool("t", {}) as span:
        span["output"] = {}
    assert NULL_TRACE.finish() is None
