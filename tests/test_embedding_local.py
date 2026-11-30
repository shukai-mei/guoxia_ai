"""本地 ONNX 嵌入：池化/归一化单元测试 + 真模型冒烟（模型未下载时跳过）。"""

from pathlib import Path

import numpy as np
import pytest

from guoxia_ai.kb.embedding import (
    EMBEDDING_DIMENSIONS,
    EmbeddingModelNotFound,
    LocalEmbeddingModel,
    cls_pool_normalize,
    l2_normalize,
)

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "bge-small-zh-v1.5"


def test_l2_normalize_unit_vectors():
    vectors = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(vectors[0], [0.6, 0.8])
    assert np.allclose(vectors[1], [0.0, 0.0])


def test_cls_pool_takes_first_token_and_normalizes():
    last_hidden = np.array(
        [[[2.0, 0.0, 0.0], [9.0, 9.0, 9.0]], [[0.0, 5.0, 0.0], [1.0, 1.0, 1.0]]]
    )
    pooled = cls_pool_normalize(last_hidden)
    assert pooled.shape == (2, 3)
    assert np.allclose(pooled[0], [1.0, 0.0, 0.0])
    assert np.allclose(pooled[1], [0.0, 1.0, 0.0])


def test_missing_model_files_raise_clear_error(tmp_path):
    with pytest.raises(EmbeddingModelNotFound, match="download-embedding-model"):
        LocalEmbeddingModel(tmp_path)


@pytest.mark.skipif(
    not (MODEL_DIR / "model.onnx").is_file(),
    reason="本地嵌入模型未下载（scripts/download-embedding-model.sh）",
)
class TestRealModel:
    def test_embed_documents_dims_and_norms(self):
        model = LocalEmbeddingModel()
        vectors = model.embed_documents(["两室一厅多少钱", "退租押金怎么算"])
        assert len(vectors) == 2
        assert all(len(v) == EMBEDDING_DIMENSIONS for v in vectors)
        for v in vectors:
            assert abs(np.linalg.norm(v) - 1.0) < 1e-4

    def test_embed_documents_is_deterministic(self):
        model = LocalEmbeddingModel()
        first = model.embed_documents(["两室一厅多少钱"])
        second = model.embed_documents(["两室一厅多少钱"])
        assert first == second

    def test_similar_queries_closer_than_unrelated(self):
        model = LocalEmbeddingModel()
        a, b, c = [
            np.array(v)
            for v in model.embed_documents(
                ["两室一厅多少钱", "两室一厅租金大概多少", "退租押金怎么算"]
            )
        ]
        assert float(a @ b) > float(a @ c)
