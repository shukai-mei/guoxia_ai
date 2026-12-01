"""本地 ONNX 嵌入（bge-small-zh-v1.5）：CLS 池化 + L2 归一化，内容哈希缓存。

模型文件（model.onnx + tokenizer.json）不入库，由 scripts/download-embedding-model.sh
下载到 models/bge-small-zh-v1.5，可用 EMBEDDING_MODEL_DIR 覆盖。
"""

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ..config import settings

EMBEDDING_DIMENSIONS = 512
MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
MAX_SEQ_LEN = 512


class EmbeddingModelNotFound(RuntimeError):
    """本地嵌入模型文件缺失，先运行 scripts/download-embedding-model.sh。"""


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def cls_pool_normalize(last_hidden: np.ndarray) -> np.ndarray:
    return l2_normalize(last_hidden[:, 0, :])


class LocalEmbeddingModel:
    def __init__(self, model_dir: str | Path | None = None):
        self.model_dir = Path(model_dir or settings.embedding_model_dir)
        onnx_path = self.model_dir / MODEL_FILE
        tokenizer_path = self.model_dir / TOKENIZER_FILE
        missing = [p.name for p in (onnx_path, tokenizer_path) if not p.is_file()]
        if missing:
            raise EmbeddingModelNotFound(
                f"嵌入模型文件缺失: {', '.join(missing)}（{self.model_dir}），"
                "请先运行 scripts/download-embedding-model.sh"
            )
        self._session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=MAX_SEQ_LEN)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self._batch_size = self._session.get_inputs()[0].shape[0]
        self._dynamic_batch = self._batch_size in (None, -1, "batch_size")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._dynamic_batch:
            return [v.tolist() for v in self._embed_batch(texts)]
        return [self._embed_batch([t])[0].tolist() for t in texts]

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(texts)
        arrays = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array(
                [e.attention_mask for e in encodings], dtype=np.int64
            ),
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        input_names = {i.name for i in self._session.get_inputs()}
        feed = {name: arr for name, arr in arrays.items() if name in input_names}
        last_hidden = self._session.run(None, feed)[0]
        if last_hidden.ndim == 3:
            return cls_pool_normalize(last_hidden)
        return l2_normalize(last_hidden)


class EmbeddingClient:
    def __init__(self, model: LocalEmbeddingModel | None = None):
        self._model = model or LocalEmbeddingModel()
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
