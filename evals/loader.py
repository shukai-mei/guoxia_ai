"""golden set 加载与结构校验（评测脚本与单测共用）。"""

from pathlib import Path

import yaml

GOLDEN_SET_PATH = Path(__file__).parent / "golden_set.yaml"

CATEGORY_COUNTS = {
    "property": 40,
    "building": 15,
    "faq": 30,
    "appointment": 10,
    "out_of_scope": 5,
}
EXPECT_TYPES = {"found", "refuse", "refuse_or_answer"}


def load_golden_set(path: str | Path = GOLDEN_SET_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cases = data["cases"]
    validate(cases)
    return cases


def validate(cases: list[dict]) -> None:
    assert isinstance(cases, list) and cases, "golden set 为空"
    assert len(cases) == 100, f"总条数应为 100，实际 {len(cases)}"

    ids = [c["id"] for c in cases]
    assert len(set(ids)) == len(ids), "用例 id 重复"

    counts: dict[str, int] = {}
    for c in cases:
        assert c.get("question"), f"{c.get('id')} 缺少 question"
        expect = c.get("expect") or {}
        assert expect.get("type") in EXPECT_TYPES, f"{c['id']} expect.type 非法"
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    for category, expected in CATEGORY_COUNTS.items():
        assert counts.get(category) == expected, (
            f"分类 {category} 应为 {expected} 条，实际 {counts.get(category, 0)}"
        )

    # 多轮组：组内 turn 连续从 1 开始，且组内用例在文件中连续
    groups: dict[str, list[int]] = {}
    last_group = None
    for c in cases:
        group = c.get("group")
        if group:
            turn = c.get("turn")
            assert isinstance(turn, int) and turn >= 1, f"{c['id']} turn 非法"
            if group != last_group and group in groups:
                raise AssertionError(f"多轮组 {group} 的用例必须连续排列")
            groups.setdefault(group, []).append(turn)
            last_group = group
        else:
            last_group = None
    for group, turns in groups.items():
        assert turns == list(range(1, len(turns) + 1)), (
            f"多轮组 {group} turn 不连续: {turns}"
        )

    assert groups, "golden set 必须包含多轮用例"
