import pytest

from guoxia_ai.kb.store import KnowledgeStore

VOCAB = ["水电费", "怎么算", "签约", "押金", "流程", "看房", "预约", "房源", "楼栋", "电梯"]


def _bow(texts: list[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        raw = [1.0 if word in text else 0.0 for word in VOCAB]
        norm = sum(x * x for x in raw) ** 0.5 or 1.0
        vectors.append([x / norm for x in raw])
    return vectors


@pytest.fixture
def store(tmp_path):
    return KnowledgeStore(tmp_path / "chroma", embed_fn=_bow, min_similarity=0.5)


def _seed(store):
    store.upsert(
        ["faq:1", "doc:7:0"],
        ["水电费怎么算？", "《水电费结算说明》· 计费方式\n水电费按实际用量计算，物业代收。"],
        [
            {"type": "faq", "key": "faq:1", "answer": "按用量计算。"},
            {"type": "doc", "key": "doc:7", "title": "水电费结算说明", "section": "计费方式"},
        ],
    )


def test_retrieve_returns_doc_with_title_section_source(store):
    _seed(store)
    items = store.retrieve("水电费怎么算", k=2)
    assert items, "相关检索应有命中"
    doc_item = next(i for i in items if i["metadata"]["type"] == "doc")
    assert doc_item["source"] == "《水电费结算说明》· 计费方式"
    assert doc_item["metadata"]["title"] == "水电费结算说明"


def test_below_threshold_returns_empty(store):
    _seed(store)
    items = store.retrieve("有什么房源推荐", k=2)
    assert items == []


def test_faq_item_source_label(store):
    _seed(store)
    items = store.retrieve("水电费怎么算？", k=2)
    faq_item = next(i for i in items if i["metadata"]["type"] == "faq")
    assert faq_item["source"] == "参考常见问题"
    assert faq_item["metadata"]["answer"] == "按用量计算。"


def test_type_filter_limits_results(store):
    _seed(store)
    items = store.retrieve("水电费怎么算", k=4, type_filter="doc")
    assert items
    assert all(i["metadata"]["type"] == "doc" for i in items)


def test_delete_keys_propagates(store):
    _seed(store)
    store.delete_keys(["faq:1"])
    items = store.retrieve("水电费怎么算？", k=2)
    assert all(i["metadata"]["type"] == "doc" for i in items)
