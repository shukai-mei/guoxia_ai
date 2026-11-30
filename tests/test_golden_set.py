"""golden set 结构校验：数量、分类计数、断言类型、多轮组连续性。"""

from evals.loader import CATEGORY_COUNTS, EXPECT_TYPES, load_golden_set

CASES = load_golden_set()


def test_total_100():
    assert len(CASES) == 100


def test_category_counts():
    counts: dict[str, int] = {}
    for c in CASES:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    assert counts == CATEGORY_COUNTS


def test_ids_unique_and_questions_unique():
    ids = [c["id"] for c in CASES]
    questions = [c["question"] for c in CASES]
    assert len(set(ids)) == len(ids) == 100
    assert len(set(questions)) == len(questions) == 100


def test_expect_types_valid():
    for c in CASES:
        expect = c.get("expect") or {}
        assert expect.get("type") in EXPECT_TYPES, f"{c['id']} expect.type 非法"
        if expect["type"] == "refuse" and expect.get("not_contains"):
            assert expect["not_contains"], f"{c['id']} not_contains 为空"


def test_multi_turn_groups_contiguous():
    groups: dict[str, list[int]] = {}
    last_group = None
    for c in CASES:
        group = c.get("group")
        if group:
            turn = c.get("turn")
            assert isinstance(turn, int) and turn >= 1
            if group != last_group and group in groups:
                raise AssertionError(f"多轮组 {group} 用例必须连续排列")
            groups.setdefault(group, []).append(turn)
            last_group = group
        else:
            last_group = None
    assert len(groups) >= 2, "golden set 必须包含多轮用例"
    for group, turns in groups.items():
        assert turns == list(range(1, len(turns) + 1)), f"{group} turn 不连续: {turns}"


def test_building_mentions_match_fixtures():
    """问题里提到的苑名必须是 fixture 楼栋，保证真实模式可命中。"""
    known = ("云杉苑", "青藤苑", "桂香苑", "竹影苑")
    for c in CASES:
        rest = c["question"]
        for name in known:
            rest = rest.replace(name, "")
        assert "苑" not in rest, f"{c['id']} 提到未知楼栋: {c['question']}"
