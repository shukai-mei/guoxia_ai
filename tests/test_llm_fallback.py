import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from guoxia_ai.llm.models import ChatModelRouter, LLMUnavailableError


class _FakeModel(BaseChatModel):
    def __init__(self, answer: str | None = None, error: Exception | None = None):
        super().__init__()
        self._answer = answer
        self._error = error

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self._error is not None:
            raise self._error
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self._answer))]
        )


def test_primary_ok_uses_primary():
    router = ChatModelRouter(_FakeModel(answer="主模型"), _FakeModel(answer="备模型"))
    assert router.invoke([]) == "主模型"


def test_primary_fails_falls_back_to_fallback():
    router = ChatModelRouter(
        _FakeModel(error=RuntimeError("primary down")), _FakeModel(answer="备模型")
    )
    assert router.invoke([]) == "备模型"


def test_both_fail_raises_llm_unavailable():
    router = ChatModelRouter(
        _FakeModel(error=RuntimeError("a")), _FakeModel(error=RuntimeError("b"))
    )
    with pytest.raises(LLMUnavailableError):
        router.invoke([])
