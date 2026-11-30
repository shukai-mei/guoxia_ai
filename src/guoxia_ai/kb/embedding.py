"""DashScope 嵌入封装 + 内容哈希缓存：内容未变不重复调用嵌入接口。"""

import hashlib

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from ..config import settings

EMBEDDING_MODEL = "text-embedding-v3"
EMBEDDING_DIMENSIONS = 1024


def build_dashscope_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=settings.dashscope_api_key or "EMPTY",
        base_url=settings.dashscope_base_url,
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIMENSIONS,
    )


class EmbeddingClient:
    def __init__(self, model: Embeddings | None = None):
        self._model = model or build_dashscope_embeddings()
        self._cache: dict[str, list[float]] = {}

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        result: list[list[float]] = [None] * len(texts)  # type: ignore[list-item]
        misses: list[tuple[int, str]] = []
        for i, text in enumerate(texts):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in self._cache:
                result[i] = self._cache[digest]
            else:
                misses.append((i, digest))
        if misses:
            vectors = self._model.embed_documents([t for _, t in misses])
            for (i, digest), vector in zip(misses, vectors):
                self._cache[digest] = vector
                result[i] = vector
        return result

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def cached_count(self) -> int:
        return len(self._cache)
