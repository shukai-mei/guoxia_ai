"""Chroma 持久化向量存储与检索：type 过滤、相似度阈值兜底、来源标注。

向量索引是内容源的缓存，可整体删除后经全量同步重建。
"""

from pathlib import Path
from typing import Callable

import chromadb
from chromadb.api.types import EmbeddingFunction
from chromadb.config import Settings as ChromaSettings

COLLECTION_NAME = "kb_index"


class KnowledgeStore:
    def __init__(
        self,
        persist_dir: str | Path,
        embed_fn: Callable[[list[str]], list[list[float]]],
        min_similarity: float = 0.5,
    ):
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._embed_fn = embed_fn
        self.min_similarity = min_similarity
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
        self, query: str, k: int = 4, type_filter: str | None = None
    ) -> list[dict]:
        where = {"type": type_filter} if type_filter else None
        result = self._collection.query(
            query_texts=[query],
            n_results=k,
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
        return "guoxia-dashscope-v1"

    def get_config(self) -> dict:
        return {}

    @classmethod
    def build_from_config(cls, config: dict) -> "_EmbeddingAdapter":
        # 集合从磁盘重载时经配置重建：回落到默认 DashScope 嵌入
        from .embedding import EmbeddingClient

        return cls(EmbeddingClient().embed_texts)
