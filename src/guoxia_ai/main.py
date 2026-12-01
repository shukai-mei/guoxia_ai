import logging
from contextlib import asynccontextmanager
from pathlib import Path

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from .agent.graph import GraphBundle, build_graph
from .agent.guardrails import BudgetTracker
from .agent.intent import IntentRouter
from .agent.loop import build_planner
from .agent.memory import MemoryManager, SessionStore
from .agent.params import ParamExtractor
from .agent.synthesize import build_synthesizer
from .config import settings
from .kb.embedding import EmbeddingClient
from .kb.rerank import LLMReranker
from .kb.source import KnowledgeSource
from .kb.store import KnowledgeStore
from .kb.sync import SyncService
from .kb.triggers import SyncTriggers
from .llm.models import build_llm
from .query.channel import FreeSqlChannel
from .query.executor import QueryExecutor
from .query.sqllog import QueryLogger
from .query.sqlgen import FreeSqlGenerator
from .routes import chat, kb, sessions

logger = logging.getLogger(__name__)


def _build_kb_triggers() -> SyncTriggers | None:
    if not settings.center_base_url:
        return None
    store = KnowledgeStore(
        Path(settings.data_dir) / "chroma",
        embed_fn=EmbeddingClient().embed_texts,
        min_similarity=settings.kb_min_similarity,
    )
    sync = SyncService(
        KnowledgeSource(settings.center_base_url, settings.center_internal_token),
        store,
        Path(settings.data_dir) / "sync_watermark.json",
    )
    return SyncTriggers(sync, settings.kb_sync_interval_minutes)


async def _build_bundle(data_dir: Path) -> tuple[GraphBundle, object]:
    bundle = GraphBundle(
        router=IntentRouter(),
        extractor=ParamExtractor(),
        planner=build_planner(),
        synthesizer=build_synthesizer(),
        memory=MemoryManager(
            build_llm(settings, role="router"),
            token_budget=settings.history_token_budget,
            recent_rounds=settings.recent_rounds,
        ),
        tracker=BudgetTracker(data_dir / "app.db", daily_cap=settings.daily_cost_cap),
        logger=QueryLogger(data_dir / "app.db"),
        session_store=SessionStore(data_dir / "app.db"),
        single_turn_token_cap=settings.single_turn_token_cap,
    )
    if settings.mysql_readonly_dsn:
        bundle.executor = QueryExecutor(settings.mysql_readonly_dsn)
        if settings.free_sql_enabled:
            bundle.free_sql = FreeSqlChannel(
                FreeSqlGenerator(build_llm(settings)),
                bundle.executor,
                logger_=bundle.logger,
            )
    if settings.center_base_url:
        bundle.store = KnowledgeStore(
            data_dir / "chroma",
            embed_fn=EmbeddingClient().embed_texts,
            min_similarity=settings.kb_min_similarity,
            reranker=LLMReranker(build_llm(settings, role="rerank")),
        )
    saver_cm = AsyncSqliteSaver.from_conn_string(str(data_dir / "checkpoints.db"))
    saver = await saver_cm.__aenter__()
    bundle.graph = build_graph(checkpointer=saver)
    return bundle, saver_cm


async def _cleanup_sessions(app: FastAPI) -> None:
    bundle = app.state.bundle
    if bundle.session_store is None:
        return
    try:
        removed = await bundle.session_store.cleanup(settings.session_ttl_days)
        if removed:
            logger.info("已清理 %d 个过期会话", removed)
    except Exception:
        logger.warning("会话清理失败", exc_info=True)


async def _cleanup_job(app: FastAPI) -> None:
    await _cleanup_sessions(app)


@asynccontextmanager
async def lifespan(app: FastAPI):
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    triggers = _build_kb_triggers()
    app.state.kb_triggers = triggers
    bundle, saver_cm = await _build_bundle(data_dir)
    app.state.bundle = bundle
    scheduler = AsyncIOScheduler()
    scheduler.add_job(
        _cleanup_job,
        "interval",
        hours=24,
        args=[app],
        max_instances=1,
        coalesce=True,
    )
    scheduler.start()
    if triggers is not None:
        triggers.start()
        logger.info("知识库同步已启动（后台初始化）")
    yield
    scheduler.shutdown(wait=False)
    if triggers is not None:
        triggers.shutdown()
    await saver_cm.__aexit__(None, None, None)


app = FastAPI(title="guoxia-ai", version="0.1.0", lifespan=lifespan)
app.include_router(chat.router, prefix="/api/ai")
app.include_router(sessions.router, prefix="/api/ai")
app.include_router(kb.router, prefix="/api/internal/kb")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
