import logging

from fastapi import APIRouter, Header, HTTPException, Request

from ..config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/sync")
async def sync_notify(
    request: Request, x_internal_token: str = Header(default="")
) -> dict:
    if settings.center_internal_token and x_internal_token != settings.center_internal_token:
        raise HTTPException(status_code=401, detail="无效的内部令牌")
    triggers = getattr(request.app.state, "kb_triggers", None)
    if triggers is None:
        raise HTTPException(status_code=503, detail="知识库同步未初始化")
    triggers.trigger()
    return {"accepted": True}
