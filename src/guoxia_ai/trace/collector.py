"""显式链路采集器：节点/LLM/工具三类上下文管理器组装本轮 trace 事件树。

经 graph configurable（`configurable.trace`）注入；未启用时各调用点拿到
NULL_TRACE 替身，代码路径不变、无采集开销。ainvoke 返回后由 chat 路由
调用 finish() 取整轮 payload 落库（落库失败只告警，不影响问答）。
"""

import time
from contextlib import contextmanager
from datetime import datetime


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def usage_of(response) -> dict | None:
    """usage_metadata 真实 token；供应商未返回时为 None（缺失不阻断链路）。"""
    meta = getattr(response, "usage_metadata", None)
    if not meta:
        return None
    usage = {}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        if meta.get(key) is not None:
            usage[key] = meta[key]
    return usage or None


def serialize_messages(messages: list) -> list[dict]:
    """消息列表转可落库的轻量结构（只留角色与文本，模型输入脱敏由路由层保证）。"""
    result = []
    for msg in messages:
        if isinstance(msg, dict):
            role = msg.get("role") or msg.get("type") or ""
            content = msg.get("content", "")
        else:
            role = getattr(msg, "type", "")
            content = getattr(msg, "content", "")
        if not isinstance(content, str):
            content = "".join(str(part) for part in (content or []))
        result.append({"role": role, "content": content})
    return result


class TraceCollector:
    def __init__(self, trace_id: str, session_id: str, turn_index: int = 1):
        self.trace_id = trace_id
        self.session_id = session_id
        self.turn_index = turn_index
        self.created_at = _now()
        self._started = time.perf_counter()
        self._nodes: list[dict] = []
        self._stack: list[dict] = []

    def _attach(self, span: dict) -> None:
        if self._stack:
            self._stack[-1].setdefault("children", []).append(span)
        else:
            self._nodes.append(span)

    @contextmanager
    def node(self, name: str, **attrs):
        span = {"name": name, "started_at": _now(), "elapsed_ms": None}
        span.update(attrs)
        self._attach(span)
        self._stack.append(span)
        started = time.perf_counter()
        try:
            yield span
        finally:
            span["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
            self._stack.pop()

    @contextmanager
    def llm(self, role: str, model: str, prompt):
        span = {
            "kind": "llm",
            "role": role,
            "model": model,
            "prompt": prompt,
            "completion": None,
            "usage": None,
            "error": None,
            "elapsed_ms": None,
        }
        self._attach(span)
        started = time.perf_counter()
        try:
            yield span
        finally:
            span["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)

    @contextmanager
    def tool(self, name: str, input_):
        span = {
            "kind": "tool",
            "name": name,
            "input": input_,
            "output": None,
            "error": None,
            "elapsed_ms": None,
        }
        self._attach(span)
        started = time.perf_counter()
        try:
            yield span
        finally:
            span["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)

    def finish(
        self,
        *,
        path_used: str | None = None,
        loop_rounds: int = 0,
        tool_errors: list[str] | None = None,
        budget_relaxed: bool = False,
        guard_flags: dict | None = None,
    ) -> dict:
        llm_spans: list[dict] = []
        tool_spans: list[dict] = []
        self._walk(self._nodes, llm_spans, tool_spans)
        total_tokens = None
        for span in llm_spans:
            usage = span.get("usage")
            if not usage:
                continue
            if total_tokens is None:
                total_tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            for key in total_tokens:
                if usage.get(key) is not None:
                    total_tokens[key] += usage[key]
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "created_at": self.created_at,
            "path_used": path_used,
            "nodes": self._nodes,
            "summary": {
                "loop_rounds": int(loop_rounds or 0),
                "tool_errors": list(tool_errors or []),
                "budget_relaxed": bool(budget_relaxed),
                "total_tokens": total_tokens,
                "elapsed_ms": round((time.perf_counter() - self._started) * 1000, 1),
                "llm_calls": len(llm_spans),
                "tool_calls": len(tool_spans),
                "guard_flags": guard_flags or None,
            },
        }

    @staticmethod
    def _walk(children: list[dict], llm_spans: list, tool_spans: list) -> None:
        for child in children:
            kind = child.get("kind")
            if kind == "llm":
                llm_spans.append(child)
            elif kind == "tool":
                tool_spans.append(child)
            else:
                TraceCollector._walk(child.get("children") or [], llm_spans, tool_spans)


class _NullTrace:
    """trace 未启用时的替身：上下文直接放行，不产生任何采集结构。"""

    @contextmanager
    def node(self, name: str, **attrs):
        yield {}

    @contextmanager
    def llm(self, role: str, model: str, prompt):
        yield {}

    @contextmanager
    def tool(self, name: str, input_):
        yield {}

    def finish(self, **kwargs):
        return None


NULL_TRACE = _NullTrace()
