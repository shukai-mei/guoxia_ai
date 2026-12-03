"""retrieval set 结构校验：类别覆盖、期望来源标识、mock 候选形状。"""

import copy

import pytest

from evals.loader import (
    RETRIEVAL_CATEGORIES,
    load_retrieval_set,
    validate_retrieval_set,
)

CASES = load_retrieval_set()


def test_non_empty_and_ids_unique():
    assert CASES
    ids = [c["id"] for c in CASES]
    assert len(set(ids)) == len(ids)


def test_all_categories_covered():
    categories = {c["category"] for c in CASES}
    assert categories == RETRIEVAL_CATEGORIES


def test_queries_and_expect_sources_non_empty():
    for c in CASES:
        assert c["query"].strip(), f"{c['id']} query 为空"
        assert c["expect_sources"], f"{c['id']} expect_sources 为空"
        for key in c["expect_sources"]:
            assert key.startswith(tuple(f"{t}:" for t in RETRIEVAL_CATEGORIES)), (
                f"{c['id']} 来源标识 {key!r} 缺少类别前缀"
            )


def test_mock_candidates_shape():
    for c in CASES:
        for cand in c.get("mock_candidates") or []:
            assert cand["key"], f"{c['id']} mock_candidates key 为空"
            assert isinstance(cand["score"], (int, float)), f"{c['id']} score 非数值"


def test_invalid_category_rejected():
    cases = copy.deepcopy(CASES)
    cases[0]["category"] = "chitchat"
    with pytest.raises(AssertionError, match="category 非法"):
        validate_retrieval_set(cases)


def test_duplicate_id_rejected():
    cases = copy.deepcopy(CASES)
    cases[1]["id"] = cases[0]["id"]
    with pytest.raises(AssertionError, match="id 重复"):
        validate_retrieval_set(cases)


def test_empty_expect_sources_rejected():
    cases = copy.deepcopy(CASES)
    cases[0]["expect_sources"] = []
    with pytest.raises(AssertionError, match="expect_sources 为空"):
        validate_retrieval_set(cases)


def test_bad_mock_candidate_rejected():
    cases = copy.deepcopy(CASES)
    cases[0]["mock_candidates"] = [{"key": "faq:x"}]
    with pytest.raises(AssertionError, match="score"):
        validate_retrieval_set(cases)
