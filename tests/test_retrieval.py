"""L1 检索评测：指标计算（recall@k/MRR/FAQ 命中率）与 mock 全量确定性。"""

from evals.loader import load_retrieval_set
from evals.retrieval import evaluate, evaluate_case, scripted_retriever, store_retriever

CASES = load_retrieval_set()


def _cand(key: str, score: float) -> dict:
    return {"metadata": {"key": key, "type": "faq"}, "score": score, "source": key}


def test_mock_full_run_passes_and_is_deterministic():
    retriever = scripted_retriever(CASES)
    first = evaluate(CASES, retriever)
    second = evaluate(CASES, retriever)
    assert first == second
    summary = first["summary"]
    assert summary["total"] == len(CASES)
    assert summary["passed"] == summary["total"]
    assert summary["recall_at_k"] == 1.0
    assert summary["mrr"] == 1.0
    assert summary["faq_hit_rate"] == 1.0
    assert set(summary["by_category"]) == {"faq", "rule", "doc"}
    for r in first["results"]:
        assert r["passed"] and r["recall_hit"] and r["mrr"] == 1.0


def test_expected_source_at_rank_two_gives_mrr_half():
    case = {"id": "x1", "category": "faq", "query": "q", "expect_sources": ["faq:t"]}
    result = evaluate_case(case, [_cand("faq:other", 0.9), _cand("faq:t", 0.8)])
    assert result["passed"] is True
    assert result["recall_hit"] is True
    assert result["mrr"] == 0.5


def test_miss_is_failed_with_zero_metrics():
    case = {"id": "x2", "category": "rule", "query": "q", "expect_sources": ["rule:t"]}
    result = evaluate_case(case, [_cand("faq:other", 0.9)])
    assert result["passed"] is False
    assert result["recall_hit"] is False
    assert result["mrr"] == 0.0


def test_multiple_expect_sources_any_hit():
    case = {
        "id": "x3",
        "category": "doc",
        "query": "q",
        "expect_sources": ["doc:a", "doc:b"],
    }
    result = evaluate_case(case, [_cand("doc:b", 0.9)])
    assert result["passed"] is True


def test_faq_hit_rate_only_counts_faq_category():
    cases = [
        {"id": "f1", "category": "faq", "query": "q1", "expect_sources": ["faq:a"]},
        {"id": "f2", "category": "faq", "query": "q2", "expect_sources": ["faq:b"]},
        {"id": "r1", "category": "rule", "query": "q3", "expect_sources": ["rule:c"]},
    ]

    def retriever(query, k=10):
        return [_cand({"q1": "faq:a", "q3": "rule:c"}.get(query, "faq:x"), 0.9)]

    report = evaluate(cases, retriever)
    summary = report["summary"]
    assert summary["total"] == 3
    assert summary["passed"] == 2
    assert summary["recall_at_k"] == round(2 / 3, 4)
    assert summary["faq_hit_rate"] == 0.5
    assert summary["by_category"] == {
        "faq": {"total": 2, "passed": 1},
        "rule": {"total": 1, "passed": 1},
    }
    assert [r["id"] for r in report["results"] if not r["passed"]] == ["f2"]


def test_candidates_without_metadata_key_are_ignored():
    case = {"id": "x4", "category": "faq", "query": "q", "expect_sources": ["faq:t"]}
    result = evaluate_case(case, [{"text": "无 key 候选"}])
    assert result["passed"] is False
    assert result["retrieved"] == [{"key": None, "score": None, "rerank_score": None}]


def test_store_retriever_forwards_k():
    class _Store:
        def __init__(self):
            self.calls: list[tuple] = []

        def retrieve(self, query, k=None):
            self.calls.append((query, k))
            return []

    store = _Store()
    retriever = store_retriever(store)
    retriever("问题", 7)
    assert store.calls == [("问题", 7)]
