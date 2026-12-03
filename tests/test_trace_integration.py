"""链路采集端到端：mock 组件跑一轮完整会话，验证 trace 事件树完整并落库可查。"""

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from guoxia_ai.agent.graph import GraphBundle, build_graph
from guoxia_ai.trace.collector import TraceCollector
from guoxia_ai.trace.store import TraceStore

from evals.mock_bundle import MockExecutor, MockExtractor, MockPlanner, MockRouter, MockStore, MockSynthesizer


def _mock_bundle(tmp_path, max_rounds=None):
    return GraphBundle(
        router=MockRouter(),
        extractor=MockExtractor(),
        planner=MockPlanner(),
        synthesizer=MockSynthesizer(),
        executor=MockExecutor(),
        store=MockStore(),
        max_rounds=max_rounds,
    )


async def _run_turn(tmp_path, question, bundle=None, checkpointer=None):
    bundle = bundle or _mock_bundle(tmp_path)
    collector = TraceCollector("trace-x", "session-x", turn_index=1)
    result = await bundle.graph.ainvoke(
        {"messages": [("user", question)]},
        config={"configurable": {"bundle": bundle, "thread_id": "session-x", "trace": collector}},
    )
    return result, collector.finish(
        path_used=result.get("path_used"),
        loop_rounds=result.get("loop_rounds"),
        tool_errors=result.get("tool_errors"),
        budget_relaxed=result.get("budget_relaxed"),
        guard_flags=result.get("guard_flags"),
    )


def _names(payload):
    def walk(children):
        for child in children:
            if "name" in child:
                yield child["name"]
            yield from walk(child.get("children") or [])
    return list(walk(payload["nodes"]))


def _spans(payload, kind):
    found = []
    def walk(children):
        for child in children:
            if child.get("kind") == kind:
                found.append(child)
            walk(child.get("children") or [])
    walk(payload["nodes"])
    return found


@pytest.mark.asyncio
async def test_mock_turn_produces_full_trace(tmp_path):
    bundle = _mock_bundle(tmp_path)
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "ck.db")) as saver:
        bundle.graph = build_graph(checkpointer=saver)
        result, payload = await _run_turn(tmp_path, "帮我找两室的房源", bundle)
    assert result["answer"]
    assert payload["path_used"] == "synthesize"
    # 节点段：guard → route → extract → loop（含回合）→ synthesize
    names = _names(payload)
    assert names[0] == "guard_input"
    assert "route" in names
    assert "extract_params" in names
    assert "agent_loop" in names
    assert any(n.startswith("round_") for n in names)
    assert names[-1] == "synthesize"
    # 回合内 planner LLM 调用 + query_db 工具调用
    llm_spans = _spans(payload, "llm")
    assert any(s["role"] == "planner" for s in llm_spans)
    assert any(s["role"] == "synthesizer" for s in llm_spans)
    tool_spans = _spans(payload, "tool")
    assert any(s["name"] == "query_db" and s["output"]["sql"] for s in tool_spans)
    assert payload["summary"]["tool_calls"] >= 1
    assert payload["summary"]["llm_calls"] >= 2
    assert payload["summary"]["loop_rounds"] >= 1
    assert payload["summary"]["elapsed_ms"] is not None


@pytest.mark.asyncio
async def test_refuse_turn_still_collects_nodes(tmp_path):
    bundle = _mock_bundle(tmp_path)
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "ck.db")) as saver:
        bundle.graph = build_graph(checkpointer=saver)
        # 词表外闲聊 → mock 路由 chitchat → refuse
        result, payload = await _run_turn(tmp_path, "讲个笑话给我听", bundle)
    assert result["path_used"] == "refuse"
    assert payload["path_used"] == "refuse"
    names = _names(payload)
    assert names == ["guard_input", "route", "refuse"]
    assert payload["summary"]["guard_flags"] is not None


@pytest.mark.asyncio
async def test_trace_persisted_and_queryable(tmp_path):
    store = TraceStore(tmp_path / "traces.db")
    bundle = _mock_bundle(tmp_path)
    bundle.trace_store = store
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "ck.db")) as saver:
        bundle.graph = build_graph(checkpointer=saver)
        _, payload = await _run_turn(tmp_path, "云杉苑有电梯吗", bundle)
    await store.insert(payload)
    trace = await store.get_trace("trace-x")
    assert trace["session_id"] == "session-x"
    assert trace["summary"]["elapsed_ms"] is not None
    items = await store.list_session_traces("session-x")
    assert len(items) == 1
    assert items[0]["trace_id"] == "trace-x"
    assert items[0]["loop_rounds"] == trace["summary"]["loop_rounds"]
