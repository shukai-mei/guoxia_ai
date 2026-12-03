"""LLM 重排：一次模型调用对候选按与问题的相关性打分排序。

候选以编号列表交给当前提供方主模型（生产 LLM_PROVIDER=deepseek 即 DeepSeek），
要求只输出 JSON 分数数组；调用失败或输出无法解析时抛 RerankUnavailable，
调用方（kb/store.py）按原始相似度排序兜底（fail-safe），不阻断问答。
"""

import json
import logging
import re

from ..config import settings
from ..trace.collector import NULL_TRACE, usage_of

logger = logging.getLogger(__name__)

RERANK_SYSTEM_PROMPT = (
    "你是检索结果相关性评委。给定用户问题与若干候选资料，"
    "按与问题的相关程度为每条候选打分：10 分为最相关，0 分为完全不相关，可用小数。"
    "只输出 JSON 数组：长度与候选数一致、顺序与候选编号一致，不要输出任何其他内容。"
)


class RerankUnavailable(RuntimeError):
    """重排不可用（调用失败或输出无法解析），调用方按相似度排序兜底。"""


def _parse_scores(content: str, expected: int) -> list[float] | None:
    match = re.search(r"\[[^\]]*\]", content)
    if not match:
        return None
    try:
        values = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(values, list) or len(values) != expected:
        return None
    try:
        return [float(v) for v in values]
    except (TypeError, ValueError):
        return None


class LLMReranker:
    """一次调用重排全部候选，返回与 candidates 同序的相关性分。"""

    def __init__(self, model):
        self._model = model

    def rerank(self, query: str, candidates: list[str], trace=NULL_TRACE) -> list[float]:
        if not candidates:
            return []
        lines = "\n".join(f"{i + 1}. {text}" for i, text in enumerate(candidates))
        messages = [
            {"role": "system", "content": RERANK_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"问题：{query}\n候选资料：\n{lines}\n请输出分数数组。",
            },
        ]
        model_name = getattr(self._model, "model_name", None) or settings.active_model
        try:
            with trace.llm("rerank", model_name, messages) as span:
                response = self._model.invoke(messages)
                content = response.content
                if not isinstance(content, str):
                    content = "".join(str(part) for part in content)
                span["completion"] = content
                span["usage"] = usage_of(response)
            content = span["completion"]
        except Exception as exc:
            raise RerankUnavailable(f"重排调用失败: {exc}") from exc
        scores = _parse_scores(content, len(candidates))
        if scores is None:
            raise RerankUnavailable("重排输出无法解析为分数数组")
        return scores
