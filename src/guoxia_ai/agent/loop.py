"""agent loop 节点：planner LLM + 工具执行循环。

每轮 = 一次 planner 调用；planner 返回工具调用则执行工具并把结果回填循环上下文，
无工具调用视为结束信号；轮数耗尽强制终结。planner 不直接生成用户答案，
循环证据经 state 交接给 synthesize 角色。预算护栏每轮复查，防止循环放大成本。
"""

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from ..config import settings
from ..llm.models import build_llm
from ..trace.collector import serialize_messages, usage_of
from .intent import _last_user_text
from .state import bundle_of, trace_of
from .tools import (
    doc_details,
    merge_docs,
    merge_rows,
    query_db,
    retrieve_kb,
    run_query_db,
    run_retrieve_kb,
)

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """你是轻亭看房智能管家的内部规划员，负责通过调用工具收集回答用户问题所需的证据。禁止直接回答用户。
可用工具：
- query_db(query)：查询房源/楼栋数据（系统已按用户条件解析好查询参数）。适合房源、楼栋、租金、户型、电梯、自助看房等数据问题。
- retrieve_kb(query)：检索政策、规则、常见问题知识库。适合入住政策、费用规则、签约流程等问题。
规则：
1. 每轮可调用一个或多个工具；证据已足够时不再调用工具（最终回答由另一位同事依据你的证据生成，你不需要写答案）。
2. 工具返回失败或无结果时，可调整查询词或改用另一工具重试；不要重复调用刚失败的相同工具。
3. 你最多只有 {max_rounds} 轮机会，请高效规划。
4. 除工具调用外不要输出任何解释。"""


def build_planner(model=None):
    model = model or build_llm(settings)
    return model.bind_tools([query_db, retrieve_kb]).bind(
        temperature=settings.planner_temperature
    )


async def agent_loop_node(state: dict, config=None) -> dict:
    trace = trace_of(config)
    with trace.node("agent_loop"):
        bundle = bundle_of(config)
        question = _last_user_text(state)
        planner = (bundle.planner if bundle is not None and bundle.planner else build_planner())
        max_rounds = (bundle.max_rounds if bundle is not None and bundle.max_rounds
                      else settings.agent_max_rounds)

        messages = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT.format(max_rounds=max_rounds)),
            HumanMessage(content=question),
        ]
        query_result = list(state.get("query_result") or [])
        retrieved_docs = list(state.get("retrieved_docs") or [])
        tool_errors: list[str] = []
        budget_relaxed = bool(state.get("budget_relaxed"))
        cumulative = question

        model_name = getattr(planner, "model_name", None) or settings.active_model
        rounds = 0
        while rounds < max_rounds:
            rounds += 1
            with trace.node(f"round_{rounds}"):
                if bundle is not None and bundle.tracker is not None:
                    allowed, _ = await bundle.tracker.check(cumulative)
                    if not allowed:
                        return {
                            "guard_flags": {"refuse_reason": "budget"},
                            "loop_rounds": rounds,
                            "tool_errors": tool_errors,
                        }
                try:
                    with trace.llm("planner", model_name, serialize_messages(messages)) as llm_span:
                        response = planner.invoke(messages)
                except Exception as exc:
                    logger.warning("planner 调用失败，循环终止: %s", exc)
                    llm_span["error"] = str(exc)
                    break
                content = response.content
                if not isinstance(content, str):
                    content = "".join(str(part) for part in (content or []))
                llm_span["completion"] = content
                llm_span["usage"] = usage_of(response)
                tool_calls = [
                    {**call, "id": call.get("id") or f"call_{index}"}
                    for index, call in enumerate(getattr(response, "tool_calls", None) or [])
                ]
                ai_message = (
                    response
                    if isinstance(response, AIMessage)
                    else AIMessage(content=content, tool_calls=tool_calls)
                )
                messages.append(ai_message)
                cumulative += content
                if not tool_calls:
                    break
                for index, call in enumerate(tool_calls):
                    name = call.get("name")
                    args = call.get("args") or {}
                    arg_query = str(args.get("query") or "").strip() or question
                    if name == "query_db":
                        with trace.tool("query_db", {"query": arg_query}) as tool_span:
                            outcome = await run_query_db(arg_query, bundle, state, config)
                        tool_span["output"] = {
                            "ok": outcome.get("ok"),
                            "sql": outcome.get("sql"),
                            "relaxed_sql": outcome.get("relaxed_sql"),
                            "rows_count": len(outcome.get("rows") or []),
                        }
                        query_result = merge_rows(query_result, outcome["rows"])
                        if outcome.get("relaxed"):
                            budget_relaxed = True
                    elif name == "retrieve_kb":
                        with trace.tool("retrieve_kb", {"query": arg_query}) as tool_span:
                            outcome = run_retrieve_kb(arg_query, bundle, state, trace=trace)
                        tool_span["output"] = {
                            "ok": outcome.get("ok"),
                            "docs": doc_details(outcome.get("docs") or []),
                        }
                        retrieved_docs = merge_docs(retrieved_docs, outcome["docs"])
                    else:
                        outcome = {"ok": False, "text": f"未知工具: {name}"}
                        with trace.tool(name or "unknown_tool", {"query": arg_query}) as tool_span:
                            tool_span["error"] = outcome["text"]
                    messages.append(
                        ToolMessage(
                            content=outcome["text"],
                            tool_call_id=str(call.get("id") or f"call_{index}"),
                        )
                    )
                    cumulative += outcome["text"]
                    if not outcome.get("ok"):
                        tool_errors.append(outcome["text"])
                        if tool_span.get("error") is None:
                            tool_span["error"] = outcome["text"]
        return {
            "query_result": query_result,
            "retrieved_docs": retrieved_docs,
            "loop_rounds": rounds,
            "tool_errors": tool_errors,
            "budget_relaxed": budget_relaxed,
        }
