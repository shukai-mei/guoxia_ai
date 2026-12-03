"""内部查询接口：trace/评测报告供 center 代理与小二端消费。

鉴权与 kb.py 一致：X-Internal-Token 未配置时一律 401（fail-closed），
不存在或未初始化返回 404/503，不泄露内部细节。
"""

import logging

from fastapi import APIRouter, Header, HTTPException, Request

from ..config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


def _require_token(x_internal_token: str) -> None:
    if settings.center_internal_token and x_internal_token != settings.center_internal_token:
        raise HTTPException(status_code=401, detail="无效的内部令牌")


def _trace_store(request: Request):
    store = getattr(request.app.state.bundle, "trace_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="链路存储未初始化")
    return store


@router.get("/traces/{trace_id}")
async def get_trace(
    trace_id: str, request: Request, x_internal_token: str = Header(default="")
) -> dict:
    _require_token(x_internal_token)
    trace = await _trace_store(request).get_trace(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="trace 不存在")
    return trace


@router.get("/sessions/{session_id}/traces")
async def list_session_traces(
    session_id: str, request: Request, x_internal_token: str = Header(default="")
) -> dict:
    _require_token(x_internal_token)
    bundle = request.app.state.bundle
    session_store = getattr(bundle, "session_store", None)
    if session_store is not None and session_store.get_meta(session_id) is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    items = await _trace_store(request).list_session_traces(session_id)
    return {"session_id": session_id, "traces": items}


@router.get("/evals")
async def list_evals(request: Request, x_internal_token: str = Header(default="")) -> dict:
    _require_token(x_internal_token)
    reports = await _trace_store(request).list_reports()
    return {"reports": reports}


@router.get("/evals/{report_id}")
async def get_eval(
    report_id: str, request: Request, x_internal_token: str = Header(default="")
) -> dict:
    _require_token(x_internal_token)
    report = await _trace_store(request).get_report(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="评测报告不存在")
    return report
