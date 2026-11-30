import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from .config import settings
from .kb.embedding import EmbeddingClient
from .kb.source import KnowledgeSource
from .kb.store import KnowledgeStore
from .kb.sync import SyncService
from .kb.triggers import SyncTriggers
from .routes import chat, kb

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    triggers = _build_kb_triggers()
    app.state.kb_triggers = triggers
    if triggers is not None:
        triggers.start()
        logger.info("知识库同步已启动（后台初始化）")
    yield
    if triggers is not None:
        triggers.shutdown()


app = FastAPI(title="guoxia-ai", version="0.1.0", lifespan=lifespan)
app.include_router(chat.router, prefix="/api/ai")
app.include_router(kb.router, prefix="/api/internal/kb")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
