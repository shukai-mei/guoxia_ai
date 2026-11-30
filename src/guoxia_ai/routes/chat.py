import json
import uuid
from typing import AsyncGenerator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..agent.graph import build_graph
from ..config import settings

router = APIRouter()

_graph = build_graph()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _chunks(text: str, size: int = 4) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


async def _event_stream(req: ChatRequest) -> AsyncGenerator[str, None]:
    session_id = req.session_id or uuid.uuid4().hex
    yield _sse("meta", {"session_id": session_id, "model": settings.qwen_primary_model})
    try:
        yield _sse("status", {"text": "正在思考..."})
        result = await _graph.ainvoke({"messages": [("user", req.message)]})
        for chunk in _chunks(result.get("answer") or ""):
            yield _sse("token", {"text": chunk})
        yield _sse("done", {"sources": result.get("sources") or []})
    except Exception:
        yield _sse("error", {"message": "服务暂不可用，请稍后再试"})


@router.post("/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        _event_stream(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
