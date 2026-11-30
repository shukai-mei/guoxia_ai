from guoxia_ai.config import load_settings
from guoxia_ai.llm.models import build_llm


def test_build_llm_deepseek_provider():
    s = load_settings({"LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "sk-test"})
    for role in ("primary", "router"):
        model = build_llm(s, role=role)
        assert model.model_name == "deepseek-chat"
        assert str(model.openai_api_base).rstrip("/") == "https://api.deepseek.com/v1"
        assert model.openai_api_key.get_secret_value() == "sk-test"


def test_build_llm_qwen_default():
    s = load_settings({"DASHSCOPE_API_KEY": "sk-qwen"})
    assert build_llm(s).model_name == "qwen-plus"
    assert build_llm(s, role="router").model_name == "qwen-turbo"


def test_active_model_matches_provider():
    assert load_settings({"LLM_PROVIDER": "deepseek"}).active_model == "deepseek-chat"
    assert load_settings({}).active_model == "qwen-plus"
