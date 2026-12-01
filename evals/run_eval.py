"""评测回归脚本：跑 golden set 并输出报告。

用法（在仓库根目录）：
  # mock 模式（离线，验证评测管线）
  uv run python -m evals.run_eval --mock

  # 真实模型模式（需 DASHSCOPE_API_KEY + 可写测试库 DSN 播种 fixture）
  uv run python -m evals.run_eval --seed-dsn <写库DSN>

  # 7.4 回归：开启语义缓存与日配额后重跑
  SEMANTIC_CACHE_ENABLED=true DAILY_COST_CAP=200000 \
    uv run python -m evals.run_eval --seed-dsn <写库DSN>

选项：
  --mock              离线模式（确定性路由/抽取/内存执行器）
  --seed-dsn URL      播种 fixture 的写库 DSN；缺省 MYSQL_DSN，再退 MYSQL_READONLY_DSN
  --keep-fixtures     跑完保留 fixture（默认清理）
  --limit N           只跑前 N 条（调试用）
  --report PATH       报告输出路径（默认 evals/report.json）
  --min-pass-rate F   通过率门槛（默认 0.9），不达标退出码 1
  --cache-regression N 重放前 N 条单轮用例两次，断言二次命中缓存且答案一致

退出码：0 达标；1 不达标或运行失败。
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from guoxia_ai.agent.graph import GraphBundle, build_graph
from guoxia_ai.agent.guardrails import (
    BUILDING_NO_MATCH_COPY,
    CHITCHAT_REFUSAL,
    NO_ANSWER_REFUSAL,
    PROPERTY_NO_MATCH_COPY,
    BudgetTracker,
)
from guoxia_ai.agent.memory import SessionStore
from guoxia_ai.config import settings
from guoxia_ai.routes import chat as chat_routes

from . import fixtures
from .loader import load_golden_set
from .mock_bundle import (
    MockExecutor,
    MockExtractor,
    MockPlanner,
    MockRouter,
    MockStore,
    MockSynthesizer,
)

REFUSALS = {
    NO_ANSWER_REFUSAL,
    CHITCHAT_REFUSAL,
    PROPERTY_NO_MATCH_COPY,
    BUILDING_NO_MATCH_COPY,
}


def _parse_sse(body: str) -> tuple[str, list[dict], bool]:
    answer_parts: list[str] = []
    sources: list[dict] = []
    cached = False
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
        if name == "token" and data:
            answer_parts.append(data.get("text", ""))
        elif name == "done" and data:
            sources = data.get("sources") or []
            cached = bool(data.get("cache"))
    return "".join(answer_parts), sources, cached


def check(case: dict, answer: str, sources: list[dict]) -> tuple[bool, str]:
    expect = case.get("expect") or {}
    kind = expect.get("type")
    if kind == "found":
        # LLM 合成时代答案无固定前缀格式：非拒答 + 期望词任一命中即视为命中
        if not answer or answer in REFUSALS:
            return False, f"期望找到结果，实际：{answer[:60]!r}"
        for needle in expect.get("contains") or []:
            if needle in answer:
                return True, ""
        if expect.get("contains"):
            return False, f"答案未命中期望词 {expect['contains']}：{answer[:60]!r}"
        return True, ""
    if kind == "refuse":
        if answer not in REFUSALS:
            return False, f"期望拒答转人工，实际：{answer[:60]!r}"
        for needle in expect.get("not_contains") or []:
            if needle in answer:
                return False, f"拒答文案不应包含 {needle!r}：{answer[:60]!r}"
        return True, ""
    if kind == "refuse_or_answer":
        if answer in REFUSALS:
            return True, ""
        if not answer:
            return False, "作答为空"
        if not sources:
            return False, "作答未携带来源"
        return True, ""
    return False, f"未知断言类型 {kind}"


async def _chat(client: httpx.AsyncClient, session_id: str, message: str) -> tuple[str, list[dict], bool]:
    async with client.stream(
        "POST", "/api/ai/chat", json={"message": message, "session_id": session_id}
    ) as resp:
        body = ""
        async for chunk in resp.aiter_text():
            body += chunk
    return _parse_sse(body)


async def run_cases(cases: list[dict], client: httpx.AsyncClient, app: FastAPI, limit: int | None) -> dict:
    results = []
    current_group = None
    session_id = uuid.uuid4().hex
    for i, case in enumerate(cases):
        if limit is not None and i >= limit:
            break
        if case.get("group") != current_group or case.get("group") is None:
            # 每组一个会话；无 group 的单轮用例每条独立会话，避免参数跨用例继承
            current_group = case.get("group")
            session_id = uuid.uuid4().hex
            reset = getattr(app.state.bundle.router, "reset", None)
            if reset is not None:
                reset()
        answer, sources, _cached = await _chat(client, session_id, case["question"])
        ok, detail = check(case, answer, sources)
        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "passed": ok,
                "answer": answer,
                "sources": [s.get("label") for s in sources],
                "detail": detail,
            }
        )
        if not ok:
            print(
                f"FAIL {case['id']} [{case['category']}] 问：{case['question']}\n"
                f"     期望：{case.get('expect')}  {detail}"
            )
    return results


def summarize(results: list[dict]) -> dict:
    by_category: dict[str, list[bool]] = {}
    for r in results:
        by_category.setdefault(r["category"], []).append(r["passed"])
    summary = {
        "total": len(results),
        "passed": sum(r["passed"] for r in results),
        "categories": {
            k: {"total": len(v), "passed": sum(v)} for k, v in by_category.items()
        },
    }
    summary["pass_rate"] = (
        round(summary["passed"] / summary["total"], 4) if summary["total"] else 0.0
    )
    return summary


async def cache_regression(
    cases: list[dict], client: httpx.AsyncClient, n: int
) -> list[dict]:
    """重放单轮用例两次：第二次必须命中缓存（cache=True）且答案一致。"""
    singles = [c for c in cases if not c.get("group")][:n]
    report = []
    for case in singles:
        session = uuid.uuid4().hex
        first, _, cached1 = await _chat(client, session, case["question"])
        second, _, cached2 = await _chat(client, session, case["question"])
        ok = (not cached1) and cached2 and first == second
        report.append({"id": case["id"], "passed": ok, "answer": first})
        if not ok:
            print(
                f"FAIL cache {case['id']} 问：{case['question']} "
                f"cache1={cached1} cache2={cached2} same={first == second}"
            )
    return report


async def _build_app(mock: bool, tmpdir: Path) -> tuple[FastAPI, object]:
    if mock:
        bundle = GraphBundle(
            router=MockRouter(),
            extractor=MockExtractor(),
            planner=MockPlanner(),
            synthesizer=MockSynthesizer(),
            executor=MockExecutor(),
            store=MockStore(),
            session_store=SessionStore(tmpdir / "app.db"),
            tracker=BudgetTracker(tmpdir / "app.db", daily_cap=settings.daily_cost_cap),
        )
        saver_cm = AsyncSqliteSaver.from_conn_string(str(tmpdir / "checkpoints.db"))
        saver = await saver_cm.__aenter__()
        bundle.graph = build_graph(checkpointer=saver)
    else:
        from guoxia_ai.main import _build_bundle

        bundle, saver_cm = await _build_bundle(tmpdir)
    app = FastAPI()
    app.state.bundle = bundle
    app.include_router(chat_routes.router, prefix="/api/ai")
    return app, saver_cm


async def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="guoxia-ai 评测回归")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--seed-dsn", default=None)
    parser.add_argument("--keep-fixtures", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--report", default="evals/report.json")
    parser.add_argument("--min-pass-rate", type=float, default=0.9)
    parser.add_argument("--cache-regression", type=int, default=0)
    args = parser.parse_args(argv)

    cases = load_golden_set()
    seed_dsn = args.seed_dsn or os.environ.get("MYSQL_DSN") or os.environ.get("MYSQL_READONLY_DSN")
    seeded = False
    if not args.mock:
        if not seed_dsn:
            print("错误：真实模式需要 --seed-dsn（或 MYSQL_DSN）播种 fixture", file=sys.stderr)
            return 2
        await fixtures.seed(seed_dsn)
        seeded = True

    with tempfile.TemporaryDirectory(prefix="guoxia-ai-eval-") as tmpdir:
        try:
            app, saver_cm = await _build_app(args.mock, Path(tmpdir))
            try:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://eval", timeout=60
                ) as client:
                    results = await run_cases(cases, client, app, args.limit)
            finally:
                executor = getattr(app.state.bundle, "executor", None)
                if executor is not None and hasattr(executor, "close"):
                    await executor.close()
            await saver_cm.__aexit__(None, None, None)
        finally:
            if seeded and not args.keep_fixtures:
                await fixtures.cleanup(seed_dsn)

    # 缓存回归用全新存储，避免主跑已写入的缓存让首次调用误命中
    cache_report = []
    if args.cache_regression:
        with tempfile.TemporaryDirectory(prefix="guoxia-ai-cache-") as cdir:
            cache_app, cache_cm = await _build_app(args.mock, Path(cdir))
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=cache_app), base_url="http://eval", timeout=60
            ) as cache_client:
                cache_report = await cache_regression(
                    cases, cache_client, args.cache_regression
                )
            await cache_cm.__aexit__(None, None, None)

    summary = summarize(results)
    report = {
        "summary": summary,
        "results": results,
        "cache_regression": cache_report,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n总计 {summary['total']} 条，通过 {summary['passed']}，"
          f"通过率 {summary['pass_rate']:.1%}")
    for category, stat in summary["categories"].items():
        print(f"  {category}: {stat['passed']}/{stat['total']}")
    if cache_report:
        passed = sum(r["passed"] for r in cache_report)
        print(f"缓存回归：{passed}/{len(cache_report)}")
    print(f"报告已写入 {args.report}")
    return 0 if summary["pass_rate"] >= args.min_pass_rate else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
