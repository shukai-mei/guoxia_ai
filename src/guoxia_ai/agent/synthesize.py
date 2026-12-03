"""统一 LLM 合成输出角色：唯一对外回答出口。

输入 = 用户问题 + 意图 + 结构化参数 + 循环证据（查询行/检索片段，含 FAQ 答案与来源）；
输出 = 最终答案文本。合成模型不可用时返回"服务暂不可用"文案，绝不回显检索原文；
证据为空时不进入本节点（由图路由直接拒答，不调用合成模型）。
"""

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from ..config import settings
from ..llm.models import build_llm
from ..trace.collector import NULL_TRACE, serialize_messages, usage_of
from .guardrails import (
    BUILDING_NO_MATCH_COPY,
    NO_ANSWER_REFUSAL,
    PROPERTY_NO_MATCH_COPY,
    SERVICE_UNAVAILABLE_COPY,
    mask_phone,
)
from .intent import _last_user_text
from .state import bundle_of, trace_of
from .tools import RELAX_NOTE, docs_text, rows_text

logger = logging.getLogger(__name__)

SYNTHESIZE_SYSTEM_PROMPT = """你是轻亭看房智能管家的对外回答员。请依据系统提供的证据回答用户问题。
要求：
1. 用中文回答，口语化、简洁友好，先给结论再补充细节。
2. 严格基于证据，不得编造证据中没有的房源、价格、政策等信息。
3. 证据不足以回答时，只回复「{no_answer}」，不要自由发挥。
4. 房源信息保留楼栋、户型、面积、租金等关键字段；知识库内容按用户问法组织语言。
5. 证据中带有「放宽预算」说明时，表示系统已按放宽后的预算返回最接近的房源，
   必须如实作答并说明已放宽预算，不得视为证据不足而拒绝回答。"""


def build_synthesizer(model=None):
    model = model or build_llm(settings)
    return model.bind(temperature=settings.synthesize_temperature)


def evidence_text(state: dict) -> str:
    parts = []
    rows = state.get("query_result") or []
    if rows:
        text = rows_text(rows, state.get("intent"))
        if state.get("budget_relaxed"):
            text += f"\n{RELAX_NOTE}"
        parts.append("[房源/楼栋查询结果]\n" + text)
    docs = state.get("retrieved_docs") or []
    if docs:
        parts.append("[知识库资料]\n" + docs_text(docs))
    return "\n\n".join(parts)


RELAXED_EVIDENCE_HINT = (
    "注意：以上证据中的「放宽预算」说明是系统查询结论——没有完全符合预算的房源，"
    "系统已按放宽后的预算返回最接近的结果。请先说明没有符合预算的房源，再介绍放宽后的"
    "结果，不得回复固定拒答文案。"
)
RELAXED_RETRY_HINT = (
    "系统强制指令：证据中带有「放宽预算」说明时禁止拒答，必须基于证据中的房源作答并说明放宽情况。"
)


def _invoke_synthesizer(synthesizer, messages, trace=NULL_TRACE) -> str:
    model_name = getattr(synthesizer, "model_name", None) or settings.active_model
    with trace.llm("synthesizer", model_name, serialize_messages(messages)) as span:
        response = synthesizer.invoke(messages)
        content = response.content
        if not isinstance(content, str):
            content = "".join(str(p) for p in (content or []))
        span["completion"] = content
        span["usage"] = usage_of(response)
    return span["completion"]


def synthesize_node(state: dict, config=None) -> dict:
    trace = trace_of(config)
    with trace.node("synthesize"):
        bundle = bundle_of(config)
        synthesizer = (
            bundle.synthesizer if bundle is not None and bundle.synthesizer else build_synthesizer()
        )
        question = _last_user_text(state)
        params = state.get("params") or {}
        evidence = evidence_text(state)
        human = (
            f"用户问题：{question}\n"
            f"查询条件：{json.dumps(params, ensure_ascii=False)}\n\n"
            f"{evidence}"
        )
        if state.get("budget_relaxed"):
            human += f"\n\n{RELAXED_EVIDENCE_HINT}"
        messages = [
            SystemMessage(content=SYNTHESIZE_SYSTEM_PROMPT.format(no_answer=NO_ANSWER_REFUSAL)),
            HumanMessage(content=human),
        ]
        try:
            answer = mask_phone(_invoke_synthesizer(synthesizer, messages, trace=trace).strip())
            if answer == NO_ANSWER_REFUSAL and state.get("budget_relaxed"):
                # 放宽证据仍被误判为证据不足：追加强制指令重试一次
                messages.append(HumanMessage(content=RELAXED_RETRY_HINT))
                answer = mask_phone(_invoke_synthesizer(synthesizer, messages, trace=trace).strip())
        except Exception:
            logger.exception("合成模型调用失败，返回降级文案")
            answer = SERVICE_UNAVAILABLE_COPY
        if answer == NO_ANSWER_REFUSAL and not state.get("query_result"):
            # 结构化查询查无行（即使有知识库片段也不作答）：用更贴近条件的文案替代泛化拒答
            intent = state.get("intent")
            params = state.get("params") or {}
            if intent == "property_query" and params:
                answer = PROPERTY_NO_MATCH_COPY
            elif intent == "building_query" and params:
                answer = BUILDING_NO_MATCH_COPY
        docs = state.get("retrieved_docs") or []
        sources = []
        seen = set()
        if state.get("query_result"):
            # 查询行同样是作答凭据，统一携带来源标注（无凭据不编造的契约）
            sources.append({"label": "房源数据"})
            seen.add("房源数据")
        for doc in docs:
            label = doc.get("source")
            if label and label not in seen:
                seen.add(label)
                sources.append({"label": label})
        if answer == SERVICE_UNAVAILABLE_COPY:
            sources = []
        return {
            "answer": answer,
            "messages": [("ai", answer)],
            "path_used": "synthesize",
            "sources": sources,
        }
