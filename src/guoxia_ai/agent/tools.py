"""循环工具：query_db / retrieve_kb。

schema 声明用 langchain @tool 仅作 bind_tools 广告（执行走 bundle 注入的真实通道）；
工具结果以纯文本回填循环上下文，失败/无结果返回明确文案供 planner 下一轮决策。
证据（行/片段）按 key 去重累积进 state 的 query_result/retrieved_docs，交给合成角色。
"""

import json
import logging

from langchain_core.tools import tool

from ..config import settings
from ..query.templates import build_building_query, build_property_query, relaxable
from ..trace.collector import NULL_TRACE
from .intent import _last_user_text

logger = logging.getLogger(__name__)

CONTEXT_ROW_LIMIT = 10

NO_RESULT_DB_COPY = "没有找到符合条件的房源或楼栋（可调整条件重试，或改用知识库检索）"
NO_RESULT_KB_COPY = "知识库中没有找到相关内容（可换关键词重试，或结束查询）"
RELAX_NOTE = "（说明：没有完全符合预算的房源，以上为放宽预算后的结果，按租金从低到高排列）"


@tool
def query_db(query: str) -> str:
    """查询房源/楼栋数据库。系统已按用户条件解析好查询参数，query 为用户原始问题。"""
    return ""


@tool
def retrieve_kb(query: str) -> str:
    """检索政策、规则、常见问题知识库。query 为检索关键词或问题。"""
    return ""


def rows_text(rows: list[dict], intent: str | None) -> str:
    shown = rows[:CONTEXT_ROW_LIMIT]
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
    tail = (
        f"\n（仅展示前 {CONTEXT_ROW_LIMIT} 条，共 {len(rows)} 条）"
        if len(rows) > CONTEXT_ROW_LIMIT else ""
    )
    return f"共 {len(rows)} 条：\n{body}{tail}"


def docs_text(docs: list[dict]) -> str:
    lines = []
    for i, doc in enumerate(docs, 1):
        answer = (doc.get("metadata") or {}).get("answer")
        if answer:
            # FAQ 块只嵌入了问题文本，答案在元数据：两者一并给模型，修复"回显问题文本"缺陷
            lines.append(f"{i}. 【{doc['source']}】问题：{doc['text']}\n   答案：{answer}")
        else:
            lines.append(f"{i}. 【{doc['source']}】{doc['text']}")
    return "\n".join(lines)


async def run_query_db(query: str, bundle, state: dict, config) -> dict:
    """模板 → 空结果放宽 → 自由 SQL 通道；任何失败返回明确文案，不抛异常。"""
    intent = state.get("intent")
    params = state.get("params") or {}
    if bundle.executor is None:
        return {"ok": False, "text": "数据库查询不可用（只读数据源未配置），请改用知识库检索。",
                "rows": [], "sql": None}
    sql_query = (
        build_building_query(params)
        if intent == "building_query"
        else build_property_query(params)
    )
    try:
        rows = await bundle.executor.execute(sql_query.sql, sql_query.params)
    except Exception as exc:
        await _log_query(bundle, state, config, path="template", sql=sql_query.sql,
                         execution_ok=False, rows=[])
        return {"ok": False, "text": f"查询执行失败：{exc}（可调整条件重试，或改用知识库检索）",
                "rows": [], "sql": sql_query.sql}
    relaxed_hit = False
    relaxed_sql = None
    if not rows and intent == "property_query" and relaxable(params):
        relaxed = build_property_query(params, relax_budget=True)
        relaxed_sql = relaxed.sql
        rows = await bundle.executor.execute(relaxed.sql, relaxed.params)
        relaxed_hit = bool(rows)
    await _log_query(bundle, state, config, path="template", sql=sql_query.sql,
                     execution_ok=True, rows=rows)
    if rows:
        text = rows_text(rows, intent)
        if relaxed_hit:
            # 放宽命中必须向合成角色说明语义，否则证据与用户预算矛盾会被判「证据不足」拒答
            text += f"\n{RELAX_NOTE}"
        return {"ok": True, "text": text, "rows": rows, "relaxed": relaxed_hit,
                "sql": sql_query.sql, "relaxed_sql": relaxed_sql}
    if bundle.free_sql is not None:
        thread_id = (config or {}).get("configurable", {}).get("thread_id", "")
        outcome = await bundle.free_sql.run(
            question=query or _last_user_text(state),
            context=json.dumps(params, ensure_ascii=False),
            session_id=thread_id,
            intent=intent,
        )
        free_sql_text = getattr(outcome, "sql", None)
        if outcome.rows is not None:
            return {"ok": True, "text": rows_text(outcome.rows, intent), "rows": outcome.rows,
                    "sql": free_sql_text}
        if outcome.injection:
            return {"ok": False, "text": "查询被安全校验拒绝（请换一种问法，或改用知识库检索）",
                    "rows": [], "sql": free_sql_text}
        return {"ok": False, "text": f"查询失败：{outcome.error or '无结果'}（可调整条件重试，或改用知识库检索）",
                "rows": [], "sql": free_sql_text}
    return {"ok": False, "text": NO_RESULT_DB_COPY, "rows": [], "sql": sql_query.sql}


def run_retrieve_kb(query: str, bundle, state: dict, trace=NULL_TRACE) -> dict:
    if bundle.store is None:
        return {"ok": False, "text": "知识库不可用", "docs": []}
    if trace is NULL_TRACE:
        docs = bundle.store.retrieve(query or "", k=settings.retrieval_k)
    else:
        docs = bundle.store.retrieve(query or "", k=settings.retrieval_k, trace=trace)
    if not docs:
        return {"ok": False, "text": NO_RESULT_KB_COPY, "docs": []}
    return {"ok": True, "text": docs_text(docs), "docs": docs}


def doc_details(docs: list[dict], text_limit: int = 200) -> list[dict]:
    """召回文档的链路明细：来源/score/rerank_score 与截断文本（控制 payload 体积）。"""
    details = []
    for doc in docs:
        metadata = doc.get("metadata") or {}
        text = doc.get("text") or ""
        details.append(
            {
                "source": doc.get("source"),
                "key": metadata.get("key"),
                "type": metadata.get("type"),
                "score": doc.get("score"),
                "rerank_score": doc.get("rerank_score"),
                "text": text[:text_limit] + ("…" if len(text) > text_limit else ""),
            }
        )
    return details


def merge_rows(existing: list, rows: list) -> list:
    merged = list(existing or [])
    seen = {row.get("id") for row in merged if row.get("id") is not None}
    for row in rows:
        if row.get("id") is None or row.get("id") not in seen:
            merged.append(row)
            seen.add(row.get("id"))
    return merged


def merge_docs(existing: list, docs: list) -> list:
    merged = list(existing or [])
    seen = {(doc.get("metadata") or {}).get("key") for doc in merged}
    for doc in docs:
        key = (doc.get("metadata") or {}).get("key")
        if key is None or key not in seen:
            merged.append(doc)
            seen.add(key)
    return merged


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
