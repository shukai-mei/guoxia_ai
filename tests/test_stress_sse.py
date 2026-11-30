"""流式接口压力与长连接测试：并发 20、慢模型模拟、客户端中断释放。"""

import asyncio
import json
import time

import httpx
from fastapi import FastAPI
import uvicorn

from guoxia_ai.agent.graph import GraphBundle
from guoxia_ai.routes import chat as chat_routes


def _parse_events(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        events.append((name, data))
    return events


class _TrackingGraph:
    """统计在途请求数并支持慢模型与中断取消感知。"""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self.cancelled = False

    async def ainvoke(self, state, config=None):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay)  # 0 也让出事件循环，保证并发可观测
            return {"answer": "为您找到 1 条结果：阳光两室｜两室一厅｜60㎡｜2800元/月", "sources": []}
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.active -= 1


def _make_app(graph) -> FastAPI:
    app = FastAPI()
    app.state.bundle = GraphBundle(graph=graph)
    app.include_router(chat_routes.router, prefix="/api/ai")
    return app


async def _chat_once(client: httpx.AsyncClient, message: str) -> tuple[int, str]:
    async with client.stream("POST", "/api/ai/chat", json={"message": message}) as resp:
        body = ""
        async for chunk in resp.aiter_text():
            body += chunk
        return resp.status_code, body


def _assert_full_sequence(body: str) -> None:
    names = [name for name, _ in _parse_events(body)]
    assert names[0] == "meta"
    assert names[1] == "status"
    assert "token" in names
    assert names[-1] == "done"
    assert "error" not in names


async def test_concurrent_20_sse_all_complete():
    graph = _TrackingGraph()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_make_app(graph)), base_url="http://test"
    ) as client:
        results = await asyncio.gather(
            *(_chat_once(client, f"帮我找两室第{i}个") for i in range(20))
        )
    for status, body in results:
        assert status == 200
        _assert_full_sequence(body)
    assert graph.max_active > 1  # 请求真正并发执行
    assert graph.active == 0  # 无在途残留


async def test_slow_model_does_not_block_concurrency():
    graph = _TrackingGraph(delay=0.2)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_make_app(graph)), base_url="http://test"
    ) as client:
        started = time.monotonic()
        results = await asyncio.gather(
            *(_chat_once(client, f"慢问题{i}") for i in range(20))
        )
        elapsed = time.monotonic() - started
    assert all(status == 200 for status, _ in results)
    assert all("error" not in [n for n, _ in _parse_events(body)] for _, body in results)
    assert elapsed < 3.0  # 串行需 4s，并发应显著更快
    assert graph.active == 0


async def _start_uvicorn(app) -> tuple[object, asyncio.Task, int]:
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    for _ in range(200):
        if server.started:
            break
        await asyncio.sleep(0.02)
    assert server.started, "uvicorn 未在预期时间内启动"
    port = server.servers[0].sockets[0].getsockname()[1]
    return server, task, port


async def test_client_disconnect_cancels_server_work():
    # 用真实 uvicorn + TCP 连接：ASGITransport 不会投递 http.disconnect，
    # 客户端关闭连接后服务端必须取消在途生成器（资源释放语义）。
    graph = _TrackingGraph(delay=0.5)
    server, server_task, port = await _start_uvicorn(_make_app(graph))
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=10) as client:
            # 读到 meta 后立刻中断
            async with client.stream("POST", "/api/ai/chat", json={"message": "问一半"}) as resp:
                async for chunk in resp.aiter_text():
                    if "event: meta" in chunk:
                        break

        for _ in range(50):
            if graph.cancelled:
                break
            await asyncio.sleep(0.05)
        assert graph.cancelled  # 服务端生成器被取消，模型调用随之取消
        assert graph.active == 0

        # 中断后服务仍可正常处理新请求
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=10) as client:
            status, body = await _chat_once(client, "中断后的新问题")
        assert status == 200
        _assert_full_sequence(body)
        assert graph.active == 0
    finally:
        server.should_exit = True
        await server_task


async def test_burst_then_followups_no_leak():
    graph = _TrackingGraph()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_make_app(graph)), base_url="http://test"
    ) as client:
        await asyncio.gather(*(_chat_once(client, f"并发{i}") for i in range(20)))
        for i in range(5):
            status, body = await _chat_once(client, f"后续请求{i}")
            assert status == 200
            _assert_full_sequence(body)
    assert graph.active == 0
