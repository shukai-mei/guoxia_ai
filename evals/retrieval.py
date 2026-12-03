"""L1 检索评测：recall@k / MRR / FAQ 命中率。

真实模式经 `store_retriever` 适配 `KnowledgeStore.retrieve()`；mock 模式用
`scripted_retriever`（按用例脚本化候选，score 即相似度，降序取 top_k，
不做 LLM 重排——即「rerank 按相似度顺序降级」），保证全量结果确定性。

命中判定按候选 `metadata.key` 与用例 expect_sources 比对，不依赖文本相等。
"""

from collections.abc import Callable

Retriever = Callable[[str, int], list[dict]]


def scripted_retriever(cases: list[dict]) -> Retriever:
    by_query = {c["query"]: c.get("mock_candidates") or [] for c in cases}

    def retrieve(query: str, k: int = 10) -> list[dict]:
        ranked = sorted(by_query.get(query, []), key=lambda c: c["score"], reverse=True)
        return [
            {
                "metadata": {"key": c["key"], "type": c.get("type", "")},
                "score": c["score"],
                "source": c["key"],
            }
            for c in ranked[:k]
        ]

    return retrieve


def store_retriever(store) -> Retriever:
    def retrieve(query: str, k: int = 10) -> list[dict]:
        return store.retrieve(query, k=k)

    return retrieve


def _candidate_keys(candidates: list[dict]) -> list[str]:
    keys = []
    for cand in candidates:
        key = (cand.get("metadata") or {}).get("key")
        if key:
            keys.append(key)
    return keys


def evaluate_case(case: dict, candidates: list[dict]) -> dict:
    expected = set(case["expect_sources"])
    keys = _candidate_keys(candidates)
    rank = next((i + 1 for i, key in enumerate(keys) if key in expected), None)
    hit = rank is not None
    return {
        "id": case["id"],
        "category": case["category"],
        "query": case["query"],
        "passed": hit,
        "recall_hit": hit,
        "mrr": (1.0 / rank) if rank else 0.0,
        "expected_sources": sorted(expected),
        "retrieved": [
            {
                "key": (cand.get("metadata") or {}).get("key"),
                "score": cand.get("score"),
                "rerank_score": cand.get("rerank_score"),
            }
            for cand in candidates
        ],
    }


def _rate(hits: list[bool]) -> float:
    return round(sum(hits) / len(hits), 4) if hits else 0.0


def evaluate(cases: list[dict], retriever: Retriever, k: int = 10) -> dict:
    results = [evaluate_case(case, retriever(case["query"], k)) for case in cases]
    by_category: dict[str, dict] = {}
    for r in results:
        stat = by_category.setdefault(r["category"], {"total": 0, "passed": 0})
        stat["total"] += 1
        stat["passed"] += int(r["passed"])

    faq = [r for r in results if r["category"] == "faq"]
    total = len(results)
    summary = {
        "k": k,
        "total": total,
        "passed": sum(r["passed"] for r in results),
        "recall_at_k": _rate([r["recall_hit"] for r in results]),
        "mrr": _rate([r["mrr"] for r in results]),
        "faq_hit_rate": round(_rate([r["passed"] for r in faq]), 4) if faq else None,
        "by_category": by_category,
    }
    return {"summary": summary, "results": results}
