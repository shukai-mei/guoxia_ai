from guoxia_ai.kb.embedding import EmbeddingClient


class _FakeModel:
    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return [[float(len(t))] for t in texts]


def test_embed_cache_hits_do_not_recall_model():
    model = _FakeModel()
    client = EmbeddingClient(model=model)
    first = client.embed_texts(["水电费怎么算", "签约流程"])
    second = client.embed_texts(["水电费怎么算"])
    assert model.calls == 1
    assert second[0] == first[0]


def test_embed_new_content_calls_model_again():
    model = _FakeModel()
    client = EmbeddingClient(model=model)
    client.embed_texts(["水电费怎么算"])
    client.embed_texts(["押金怎么退"])
    assert model.calls == 2
    assert client.cached_count() == 2


def test_embed_query_uses_same_cache():
    model = _FakeModel()
    client = EmbeddingClient(model=model)
    client.embed_query("签约流程")
    client.embed_query("签约流程")
    assert model.calls == 1
