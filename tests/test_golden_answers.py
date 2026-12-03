"""golden answers 结构校验：类别覆盖、金标回复、注入语料形状。"""

import copy

import pytest

from evals.loader import RETRIEVAL_CATEGORIES, load_golden_answers, validate_golden_answers

CASES = load_golden_answers()


def test_non_empty_and_ids_unique():
    assert CASES
    ids = [c["id"] for c in CASES]
    assert len(set(ids)) == len(ids)


def test_all_categories_covered():
    categories = {c["category"] for c in CASES}
    assert categories == RETRIEVAL_CATEGORIES


def test_answers_and_corpus_non_empty():
    for c in CASES:
        assert c["answer"].strip(), f"{c['id']} answer 为空"
        assert c["corpus"], f"{c['id']} corpus 为空"
        for item in c["corpus"]:
            assert item["text"].strip(), f"{c['id']} corpus 条目 text 为空"


def test_invalid_category_rejected():
    cases = copy.deepcopy(CASES)
    cases[0]["category"] = "chitchat"
    with pytest.raises(AssertionError, match="category 非法"):
        validate_golden_answers(cases)


def test_duplicate_id_rejected():
    cases = copy.deepcopy(CASES)
    cases[1]["id"] = cases[0]["id"]
    with pytest.raises(AssertionError, match="id 重复"):
        validate_golden_answers(cases)


def test_empty_answer_rejected():
    cases = copy.deepcopy(CASES)
    cases[0]["answer"] = "  "
    with pytest.raises(AssertionError, match="answer"):
        validate_golden_answers(cases)


def test_empty_corpus_rejected():
    cases = copy.deepcopy(CASES)
    cases[0]["corpus"] = []
    with pytest.raises(AssertionError, match="corpus 为空"):
        validate_golden_answers(cases)


def test_corpus_entry_without_text_rejected():
    cases = copy.deepcopy(CASES)
    cases[0]["corpus"] = [{"source": "faq:x"}]
    with pytest.raises(AssertionError, match="text"):
        validate_golden_answers(cases)
