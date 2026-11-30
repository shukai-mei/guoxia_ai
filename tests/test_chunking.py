import pytest

from guoxia_ai.kb.chunking import HARD_LIMIT, chunk_item, split_sections


def test_faq_chunk_embeds_question_only():
    item = {
        "type": "faq",
        "key": "faq:3",
        "question": "水电费怎么算？",
        "answer": "按实际用量计算，每月由物业代收。",
        "updated_at": "2026-11-30T10:00:00",
    }
    chunks = chunk_item(item)
    assert len(chunks) == 1
    assert chunks[0].id == "faq:3"
    assert chunks[0].text == "水电费怎么算？"
    assert chunks[0].metadata["type"] == "faq"
    assert chunks[0].metadata["answer"] == "按实际用量计算，每月由物业代收。"


def test_rule_chunk_has_title_prefix():
    item = {"type": "rule", "key": "rule:1", "title": "看房须知", "content": "请提前预约。"}
    chunks = chunk_item(item)
    assert len(chunks) == 1
    assert chunks[0].text == "《看房须知》\n请提前预约。"
    assert chunks[0].metadata["type"] == "rule"


def test_doc_splits_by_sections_with_prefix():
    item = {
        "type": "doc",
        "key": "doc:7",
        "title": "水电费结算说明",
        "content": "## 计费方式\n按表计量。\n## 缴费时间\n每月 5 日前。",
    }
    chunks = chunk_item(item)
    assert len(chunks) == 2
    assert chunks[0].id == "doc:7:0"
    assert chunks[0].text.startswith("《水电费结算说明》· 计费方式")
    assert chunks[1].text.startswith("《水电费结算说明》· 缴费时间")
    assert chunks[0].metadata["section"] == "计费方式"


def test_doc_without_heading_is_single_section():
    item = {"type": "doc", "key": "doc:8", "title": "签约流程", "content": "第一步……第二步……"}
    chunks = chunk_item(item)
    assert len(chunks) == 1
    assert chunks[0].text.startswith("《签约流程》")


def test_long_section_hard_cut_with_overlap():
    text = "甲" * 1300
    item = {"type": "doc", "key": "doc:9", "title": "长文", "content": f"## 章节\n{text}"}
    chunks = chunk_item(item)
    assert len(chunks) == 3
    assert all(len(c.text) <= HARD_LIMIT + 30 for c in chunks)  # 前缀允许略超
    pieces = [c.text.split("\n", 1)[1] for c in chunks]
    assert pieces[0] == text[0:600]
    assert pieces[1] == text[550:1150]
    assert pieces[2] == text[1100:1300]
    # 相邻块重叠 50 字
    assert pieces[0][-50:] == pieces[1][:50]


def test_split_sections_empty_content():
    assert split_sections("") == [("", "")]
    assert split_sections("只有正文没有标题") == [("", "只有正文没有标题")]


def test_unknown_type_raises():
    with pytest.raises(ValueError):
        chunk_item({"type": "unknown", "key": "x"})
