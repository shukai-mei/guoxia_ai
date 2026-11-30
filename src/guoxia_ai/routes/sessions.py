"""会话生命周期接口：历史读取、清除；7 天清理由 main 的定时任务驱动。"""

import logging

from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/chat/{session_id}/history")
async def history(session_id: str, request: Request) -> dict:
    bundle = request.app.state.bundle
    state = await bundle.graph.aget_state({"configurable": {"thread_id": session_id}})
    messages = []
    if state.values:
        for msg in state.values.get("messages", []):
            role = getattr(msg, "type", "") or (msg.get("type") if isinstance(msg, dict) else "")
            content = getattr(msg, "content", "") or (msg.get("content") if isinstance(msg, dict) else "")
            if role in ("human", "ai") and isinstance(content, str):
                messages.append({"role": "user" if role == "human" else "assistant", "content": content})
    meta = bundle.session_store.get_meta(session_id) if bundle.session_store else None
    if not messages and meta is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {
        "session_id": session_id,
        "rounds": meta["message_count"] if meta else 0,
        "updated_at": meta["updated_at"] if meta else None,
        "messages": messages,
    }


@router.delete("/chat/{session_id}", status_code=204)
async def delete_session(session_id: str, request: Request) -> None:
    bundle = request.app.state.bundle
    if bundle.session_store is not None:
        await bundle.session_store.delete(session_id)
    checkpointer = getattr(bundle.graph, "checkpointer", None)
    if checkpointer is not None and hasattr(checkpointer, "adelete_thread"):
        await checkpointer.adelete_thread(session_id)
