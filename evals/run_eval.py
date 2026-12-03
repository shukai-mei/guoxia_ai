"""评测回归脚本：跑 golden set 并输出报告。

用法（在仓库根目录）：
  # mock 模式（离线，验证评测管线）
  uv run python -m evals.run_eval --mock

  # 真实模型模式（需 DASHSCOPE_API_KEY + 可写测试库 DSN 播种 fixture）
  uv run python -m evals.run_eval --seed-dsn <写库DSN>

  # 7.4 回归：开启语义缓存与日配额后重跑
  SEMANTIC_CACHE_ENABLED=true DAILY_COST_CAP=200000 \
    uv run python -m evals.run_eval --seed-dsn <写库DSN>

  # L1 检索评测（mock 确定性全量；真机用生产已同步语料库）
  uv run python -m evals.run_eval --mock --level l1

  # L2 语义评测（mock 验证管线；真机 qwen 生成/裁判 + deepseek 答题）
  uv run python -m evals.run_eval --mock --level l2
  uv run python -m evals.run_eval --level l2 --sample 10 --seed 42 --seed-dsn <写库DSN>

选项：
  --mock              离线模式（确定性路由/抽取/内存执行器）
  --level l1|l2|l3|all 评测层级（默认 l3）
  --seed-dsn URL      播种 fixture 的写库 DSN；缺省 MYSQL_DSN，再退 MYSQL_READONLY_DSN
  --keep-fixtures     跑完保留 fixture（默认清理）
  --limit N           只跑前 N 条（调试用，仅 L3）
  --sample N          抽样条数（仅 L2，配合 --seed 可复现）
  --seed S            抽样随机种子（默认 0）
  --report PATH       报告输出路径（默认 evals/report.json）
  --min-pass-rate F   通过率门槛（默认 0.9），L1/L3 不达标退出码 1
  --cache-regression N 重放前 N 条单轮用例两次，断言二次命中缓存且答案一致

退出码：0 达标；1 不达标或运行失败。
"""

import argparse
import asyncio
import json
import os
import random
import sys
import tempfile
import time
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

from . import fixtures, retrieval
from .loader import load_golden_answers, load_golden_set, load_retrieval_set
from .semantic import (
    JUDGE_VIEWS,
    AgentAnswerer,
    BareAnswerer,
    Judge,
    MockBareAnswerer,
    MockGenerator,
    MockJudge,
    QuestionGenerator,
    judge_all,
)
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


async def _last_trace_id(app, session_id: str) -> str | None:
    store = getattr(app.state.bundle, "trace_store", None)
    if store is None:
        return None
    try:
        traces = await store.list_session_traces(session_id)
    except Exception:
        return None
    return traces[-1]["trace_id"] if traces else None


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
        trace_id = await _last_trace_id(app, session_id)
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
                "trace_id": trace_id,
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


def _build_l1_retriever(mock: bool):
    """mock 走脚本化候选（相似度顺序、无 LLM 重排）；真机走生产已同步语料库。"""
    if mock:
        return retrieval.scripted_retriever(load_retrieval_set())
    from guoxia_ai.kb.embedding import EmbeddingClient
    from guoxia_ai.kb.rerank import LLMReranker
    from guoxia_ai.kb.store import KnowledgeStore
    from guoxia_ai.llm.models import build_llm

    store = KnowledgeStore(
        Path(settings.data_dir) / "chroma",
        embed_fn=EmbeddingClient().embed_texts,
        min_similarity=settings.kb_min_similarity,
        reranker=LLMReranker(build_llm(settings, role="rerank")),
    )
    return retrieval.store_retriever(store)


def _agent_chat(client, app):
    async def chat(question):
        session_id = uuid.uuid4().hex
        answer, sources, cached = await _chat(client, session_id, question)
        return answer, sources, cached, await _last_trace_id(app, session_id)

    return chat


def _write_report(report_path: str, report: dict) -> None:
    """报告 JSON 双落盘：--report 主路径 + 同目录 reports/report-<ts>.json 归档。"""
    target = Path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    ts = time.strftime("%Y%m%d-%H%M%S")
    archive = target.parent / "reports" / f"report-{ts}.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with open(archive, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def _open_report_store():
    """评测报告落库的 TraceStore（与内部查询 API 同一 traces.db）。"""
    from guoxia_ai.trace.store import TraceStore

    return TraceStore(Path(settings.data_dir) / "traces.db")


async def _persist_report(report: dict, store) -> None:
    await store.insert_report(report)


def _build_l2_components(mock: bool, chat):
    from guoxia_ai.llm.models import build_deepseek, build_qwen

    if mock:
        return MockGenerator(), MockBareAnswerer(), AgentAnswerer(chat)
    generator = QuestionGenerator(
        build_qwen(settings, model=settings.eval_generator_model),
        settings.eval_generator_model,
    )
    bare = BareAnswerer(
        build_deepseek(settings, model=settings.eval_answer_model),
        settings.eval_answer_model,
    )
    return generator, bare, AgentAnswerer(chat)


def _build_l2_judges(mock: bool) -> list:
    from guoxia_ai.llm.models import build_qwen

    views = JUDGE_VIEWS[: settings.eval_judge_count]
    if mock:
        return [MockJudge(view) for view in views]
    return [
        Judge(
            build_qwen(settings, model=settings.eval_judge_model),
            settings.eval_judge_model,
            view,
        )
        for view in views
    ]


def _judge_mode(golden, answer, sources, judges, threshold) -> dict:
    if answer is None:
        return {
            "answer": None,
            "sources": sources or [],
            "verdicts": [],
            "passed": False,
            "execution_failed": True,
            "error": "答题失败",
        }
    verdict = judge_all(golden, answer, judges, threshold)
    return {
        "answer": answer,
        "sources": sources or [],
        "verdicts": verdict["verdicts"],
        "passed": verdict["passed"],
        "execution_failed": verdict["execution_failed"],
        "error": "裁判不可用" if verdict["execution_failed"] else None,
    }


def _l2_case(
    case: dict, question: str | None, bare: dict, agent: dict, trace_id: str | None = None
) -> dict:
    if question is None:
        failed_mode = {"answer": None, "sources": [], "verdicts": [],
                       "passed": False, "execution_failed": True, "error": "问题生成失败"}
        return {
            "id": case["id"],
            "category": case["category"],
            "question": None,
            "golden": case["answer"],
            "execution_failed": True,
            "error": "问题生成失败",
            "passed": False,
            "trace_id": trace_id,
            "modes": {"bare": failed_mode, "agent": failed_mode},
        }
    failed = bare["execution_failed"] or agent["execution_failed"]
    error = None
    if failed:
        error = agent["error"] or bare["error"]
    return {
        "id": case["id"],
        "category": case["category"],
        "question": question,
        "golden": case["answer"],
        "execution_failed": failed,
        "error": error,
        "passed": (not failed) and bare["passed"] and agent["passed"],
        "trace_id": trace_id,
        "modes": {"bare": bare, "agent": agent},
    }


async def run_l2(mock: bool, sample: int | None, seed: int, chat) -> dict:
    cases = load_golden_answers()
    if sample is not None:
        rng = random.Random(seed)
        cases = rng.sample(cases, min(sample, len(cases)))
    generator, bare_answerer, agent_answerer = _build_l2_components(mock, chat)
    judges = _build_l2_judges(mock)
    threshold = settings.eval_judge_threshold

    results = []
    for case in cases:
        question = generator.generate(case["answer"])
        if question is None:
            results.append(_l2_case(case, None, {}, {}))
            continue
        bare_answer = bare_answerer.answer(question, case["corpus"])
        agent_answer, agent_sources, trace_id = await agent_answerer.answer(question)
        bare_mode = _judge_mode(
            case["answer"], bare_answer, None, judges, threshold
        )
        agent_mode = _judge_mode(
            case["answer"], agent_answer, agent_sources, judges, threshold
        )
        results.append(_l2_case(case, question, bare_mode, agent_mode, trace_id))

    executed = [r for r in results if not r["execution_failed"]]
    by_mode: dict[str, dict] = {}
    for mode in ("bare", "agent"):
        mode_executed = [
            r for r in results if not r["modes"][mode]["execution_failed"]
        ]
        by_mode[mode] = {
            "executed": len(mode_executed),
            "passed": sum(r["modes"][mode]["passed"] for r in mode_executed),
        }
    summary = {
        "total": len(results),
        "executed": len(executed),
        "execution_failed": len(results) - len(executed),
        "passed": sum(r["passed"] for r in results),
        "pass_rate": (
            round(sum(r["passed"] for r in results) / len(executed), 4)
            if executed
            else 0.0
        ),
        "sample": sample,
        "seed": seed,
        "by_mode": by_mode,
    }
    return {"summary": summary, "results": results}


async def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="guoxia-ai 评测回归")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--level", choices=["l1", "l2", "l3", "all"], default="l3")
    parser.add_argument("--seed-dsn", default=None)
    parser.add_argument("--keep-fixtures", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report", default="evals/report.json")
    parser.add_argument("--min-pass-rate", type=float, default=0.9)
    parser.add_argument("--cache-regression", type=int, default=0)
    args = parser.parse_args(argv)

    levels = {"l1", "l2", "l3"} if args.level == "all" else {args.level}

    cases = load_golden_set()
    seed_dsn = args.seed_dsn or os.environ.get("MYSQL_DSN") or os.environ.get("MYSQL_READONLY_DSN")
    seeded = False
    if not args.mock and (levels & {"l2", "l3"}):
        if not seed_dsn:
            print("错误：真实模式需要 --seed-dsn（或 MYSQL_DSN）播种 fixture", file=sys.stderr)
            return 2
        await fixtures.seed(seed_dsn)
        seeded = True

    results: list[dict] = []
    l1_report: dict | None = None
    l2_report: dict | None = None
    if "l1" in levels:
        retrieval_cases = load_retrieval_set()
        l1_report = retrieval.evaluate(
            retrieval_cases, _build_l1_retriever(args.mock), k=settings.retrieval_k
        )

    if levels & {"l2", "l3"}:
        with tempfile.TemporaryDirectory(prefix="guoxia-ai-eval-") as tmpdir:
            try:
                app, saver_cm = await _build_app(args.mock, Path(tmpdir))
                try:
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app), base_url="http://eval", timeout=60
                    ) as client:
                        if "l3" in levels:
                            results = await run_cases(cases, client, app, args.limit)
                        if "l2" in levels:
                            l2_report = await run_l2(
                                args.mock,
                                args.sample,
                                args.seed,
                                _agent_chat(client, app),
                            )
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
    created_at = time.strftime("%Y-%m-%d %H:%M:%S")
    report = {
        "report_id": uuid.uuid4().hex,
        "created_at": created_at,
        "mode": "mock" if args.mock else "real",
        "summary": summary,
        "results": results,
        "cache_regression": cache_report,
        "levels": {},
    }
    if l1_report is not None:
        s = l1_report["summary"]
        report["levels"]["l1"] = {
            **l1_report,
            "passed": s["passed"],
            "total": s["total"],
            "pass_rate": round(s["passed"] / s["total"], 4) if s["total"] else 0.0,
        }
    if l2_report is not None:
        s = l2_report["summary"]
        report["levels"]["l2"] = {
            **l2_report,
            "passed": s["passed"],
            "total": s["total"],
            "pass_rate": s["pass_rate"],
        }
    if results:
        report["levels"]["l3"] = {
            "summary": summary,
            "results": results,
            "passed": summary["passed"],
            "total": summary["total"],
            "pass_rate": summary["pass_rate"],
        }
    _write_report(args.report, report)
    if not args.mock:
        try:
            await _persist_report(report, _open_report_store())
        except Exception as exc:
            print(f"警告：评测报告落库失败: {exc}", file=sys.stderr)

    failures: list[str] = []
    if l1_report is not None:
        s = l1_report["summary"]
        print(f"\nL1 检索评测 {s['total']} 条：recall@{s['k']} 命中率 {s['recall_at_k']:.1%}，"
              f"MRR {s['mrr']}，FAQ 命中率 {s['faq_hit_rate']}")
        for category, stat in s["by_category"].items():
            print(f"  {category}: {stat['passed']}/{stat['total']}")
        if s["passed"] / s["total"] < args.min_pass_rate:
            failures.append("l1")
    if l2_report is not None:
        s = l2_report["summary"]
        print(f"\nL2 语义评测 {s['total']} 条（执行 {s['executed']}，"
              f"执行失败 {s['execution_failed']}）：通过 {s['passed']}，"
              f"通过率 {s['pass_rate']:.1%}")
        for mode, stat in s["by_mode"].items():
            print(f"  {mode}: {stat['passed']}/{stat['executed']}")
    if results:
        print(f"\nL3 规则断言总计 {summary['total']} 条，通过 {summary['passed']}，"
              f"通过率 {summary['pass_rate']:.1%}")
        for category, stat in summary["categories"].items():
            print(f"  {category}: {stat['passed']}/{stat['total']}")
        if summary["pass_rate"] < args.min_pass_rate:
            failures.append("l3")
    if cache_report:
        passed = sum(r["passed"] for r in cache_report)
        print(f"缓存回归：{passed}/{len(cache_report)}")
    if failures:
        print(f"以下层级未达通过率门槛 {args.min_pass_rate:.0%}：{', '.join(failures)}")
    print(f"报告已写入 {args.report}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
