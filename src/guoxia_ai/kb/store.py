"""Chroma 持久化向量存储与检索：type 过滤、相似度阈值兜底、LLM 重排、来源标注。

向量索引是内容源的缓存，可整体删除后经全量同步重建。
检索管道：召回 k 候选 → min_similarity 粗滤 → LLM rerank 排序取 top_n；
重排器不可用或调用失败时按原始相似度排序兜底并告警。
"""

import logging
from pathlib import Path
from typing import Callable

import chromadb
from chromadb.api.types import EmbeddingFunction
from chromadb.config import Settings as ChromaSettings

from ..config import settings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "kb_index"


class KnowledgeStore:
    def __init__(
        self,
        persist_dir: str | Path,
        embed_fn: Callable[[list[str]], list[list[float]]],
        min_similarity: float = 0.5,
        reranker: object | None = None,
        top_n: int | None = None,
    ):
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._embed_fn = embed_fn
        self.min_similarity = min_similarity
        self.reranker = reranker
        self.top_n = top_n or settings.rerank_top_n
        self._collection = self._client.get_or_create_collection(
            COLLECTION_NAME,
            embedding_function=_EmbeddingAdapter(embed_fn),
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, ids: list[str], texts: list[str], metadatas: list[dict]) -> None:
        if not ids:
            return
        self._collection.upsert(ids=ids, documents=texts, metadatas=metadatas)

    def delete_keys(self, keys: list[str]) -> None:
        if not keys:
            return
        self._collection.delete(where={"key": {"$in": keys}})

    def clear(self) -> None:
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            COLLECTION_NAME,
            embedding_function=_EmbeddingAdapter(self._embed_fn),
            metadata={"hnsw:space": "cosine"},
        )

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        type_filter: str | None = None,
        trace=None,
    ) -> list[dict]:
        where = {"type": type_filter} if type_filter else None
        result = self._collection.query(
            query_texts=[query],
            n_results=k or settings.retrieval_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        items = []
        for text, metadata, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            score = 1.0 - float(distance)
            if score < self.min_similarity:
                continue
            items.append(
                {
                    "text": text,
                    "metadata": metadata,
                    "score": score,
                    "source": _source_label(metadata),
                }
            )
        items = self._rerank(query, items, trace=trace)
        return items[: self.top_n]

    def _rerank(self, query: str, items: list[dict], trace=None) -> list[dict]:
        if self.reranker is None or len(items) <= 1:
            return items
        try:
            if trace is None:
                scores = self.reranker.rerank(query, [item["text"] for item in items])
            else:
                scores = self.reranker.rerank(query, [item["text"] for item in items], trace=trace)
            for item, score in zip(items, scores):
                item["rerank_score"] = score
            items.sort(key=lambda item: item["rerank_score"], reverse=True)
        except Exception as exc:
            logger.warning("重排失败，按原始相似度排序兜底: %s", exc)
        return items


def _source_label(metadata: dict) -> str:
    doc_type = metadata.get("type")
    if doc_type == "doc":
        title = metadata.get("title", "")
        section = metadata.get("section", "")
        return f"《{title}》· {section}" if section else f"《{title}》"
    if doc_type == "rule":
        return f"《{metadata.get('title', '看房须知')}》"
    return "参考常见问题"


class _EmbeddingAdapter(EmbeddingFunction):
    """chroma 1.x 嵌入函数协议：name/get_config/build_from_config 使配置可持久化。"""

    def __init__(self, embed_fn: Callable[[list[str]], list[list[float]]]):
        self._embed_fn = embed_fn

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self._embed_fn(input)

    @staticmethod
    def name() -> str:
        return "guoxia-bge-v1"

    def get_config(self) -> dict:
        return {}

    @classmethod
    def build_from_config(cls, config: dict) -> "_EmbeddingAdapter":
        # 集合从磁盘重载时经配置重建：回落到默认本地 BGE 嵌入
        from .embedding import EmbeddingClient

        return cls(EmbeddingClient().embed_texts)
