from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from ..config import Settings


class LLMUnavailableError(RuntimeError):
    """主备模型均不可用，由上层转为用户友好的 error 事件。"""


def build_qwen(settings: Settings, model: str | None = None) -> ChatOpenAI:
    return ChatOpenAI(
        api_key=settings.dashscope_api_key or "EMPTY",
        base_url=settings.dashscope_base_url,
        model=model or settings.qwen_primary_model,
        timeout=15,
    )


def build_deepseek(settings: Settings, model: str | None = None) -> ChatOpenAI:
    return ChatOpenAI(
        api_key=settings.deepseek_api_key or "EMPTY",
        base_url=settings.deepseek_base_url,
        model=model or settings.deepseek_model,
        timeout=15,
    )


def build_llm(settings: Settings, role: str = "primary") -> ChatOpenAI:
    """按 LLM_PROVIDER 选择模型提供方；deepseek 提供方所有角色共用 deepseek 模型。"""
    if settings.llm_provider == "deepseek":
        return build_deepseek(settings)
    return build_qwen(
        settings,
        model=settings.qwen_router_model if role == "router" else None,
    )


class ChatModelRouter:
    """主模型失败自动切备选，双失败抛 LLMUnavailableError。"""

    def __init__(self, primary: BaseChatModel, fallback: BaseChatModel | None = None):
        self.primary = primary
        self.fallback = fallback

    def invoke(self, messages: list) -> str:
        failures = []
        for label, model in (("primary", self.primary), ("fallback", self.fallback)):
            if model is None:
                continue
            try:
                content = model.invoke(messages).content
                if isinstance(content, str):
                    return content
                return "".join(str(part) for part in content)
            except Exception as exc:
                failures.append(f"{label}: {exc}")
        raise LLMUnavailableError("; ".join(failures) or "no model configured")
