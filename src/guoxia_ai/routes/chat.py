import asyncio
import json
import logging
import uuid
from typing import AsyncGenerator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..agent.guardrails import mask_phone
from ..agent.memory import is_anaphoric, normalize_question
from ..config import settings
from ..trace.collector import NULL_TRACE, TraceCollector

logger = logging.getLogger(__name__)

router = APIRouter()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _chunks(text: str, size: int = 4) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _round_hint(answer: str, rounds: int, max_rounds: int) -> str:
    if rounds >= max_rounds:
        return f"{answer}\n（本次对话已达轮数上限，建议开启新话题重新开始。）"
    return answer


async def _persist_trace(bundle, payload: dict | None) -> None:
    """链路落库在响应之后执行；任何失败只告警，不影响问答。"""
    if payload is None:
        return
    try:
        store = getattr(bundle, "trace_store", None)
        if store is not None:
            await asyncio.to_thread(store.insert, payload)
    except Exception:
        logger.warning("链路落库失败", exc_info=True)


async def _event_stream(req: ChatRequest, bundle, session_id: str) -> AsyncGenerator[str, None]:
    yield _sse("meta", {"session_id": session_id, "model": settings.active_model})
    message = mask_phone(req.message)  # 落盘与进模型前脱敏
    store = bundle.session_store

    # 语义缓存：仅独立完整提问命中；含指代或未开启时跳过
    if (
        settings.semantic_cache_enabled
        and store is not None
        and not is_anaphoric(message)
        and (cached := await store.cache_get(normalize_question(message))) is not None
    ):
        await store.touch(session_id)
        for chunk in _chunks(mask_phone(cached["answer"])):
            yield _sse("token", {"text": chunk})
        yield _sse("done", {"sources": cached["sources"], "cache": True})
        return

    rounds = await store.touch(session_id) if store is not None else 0
    try:
        yield _sse("status", {"text": "正在思考..."})
        collector = None
        trace = NULL_TRACE
        if settings.trace_enabled:
            collector = TraceCollector(
                trace_id=uuid.uuid4().hex, session_id=session_id, turn_index=rounds or 1
            )
            trace = collector
        result = await bundle.graph.ainvoke(
            {"messages": [("user", message)]},
            config={"configurable": {"bundle": bundle, "thread_id": session_id, "trace": trace}},
        )
        if collector is not None:
            await _persist_trace(
                bundle,
                collector.finish(
                    path_used=result.get("path_used"),
                    loop_rounds=result.get("loop_rounds"),
                    tool_errors=result.get("tool_errors"),
                    budget_relaxed=result.get("budget_relaxed"),
                    guard_flags=result.get("guard_flags"),
                ),
            )
        answer = mask_phone(result.get("answer") or "")  # 输出二次脱敏
        answer = _round_hint(answer, rounds, settings.session_max_rounds)
        sources = result.get("sources") or []
        for chunk in _chunks(answer):
            yield _sse("token", {"text": chunk})
        yield _sse("done", {"sources": sources})
        if bundle.tracker is not None:
            await bundle.tracker.spend(message, answer)
        if store is not None and answer and not is_anaphoric(message):
            await store.cache_put(normalize_question(message), answer, sources)
    except Exception:
        logger.exception("聊天处理失败")
        yield _sse("error", {"message": "服务暂不可用，请稍后再试"})


@router.post("/chat")
async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
    bundle = request.app.state.bundle
    session_id = req.session_id or uuid.uuid4().hex
    return StreamingResponse(
        _event_stream(req, bundle, session_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
