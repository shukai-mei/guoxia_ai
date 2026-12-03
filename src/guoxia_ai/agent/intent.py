"""意图路由：枚举分类 + 低置信度落知识检索兜底。

LLM 以 JSON 返回 {intent, confidence}；解析失败或置信度低于阈值时
一律落 retrieval 兜底（知识问答/检索通道），不强行进入结构化查询。
"""

import json
import logging
import re

from langchain_core.language_models.chat_models import BaseChatModel

from ..config import settings
from ..glossary.loader import get_glossary
from ..llm.models import build_llm
from ..trace.collector import NULL_TRACE, usage_of
from .state import ChatState

logger = logging.getLogger(__name__)

INTENTS = ("property_query", "building_query", "appointment_query", "faq_query", "chitchat")

SYSTEM_PROMPT = """你是轻亭看房智能管家的意图路由。将用户消息分类为以下五类之一：
- property_query 房源查询：找房源、问户型/租金/面积等
- building_query 楼栋查询：问楼栋信息、电梯、自助看房支持等
- appointment_query 预约咨询：预约流程、预约状态、时间等
- faq_query 知识问答：水电费、签约、押金、政策等知识性问题
- chitchat 闲聊转人工：寒暄或与本业务无关

只输出 JSON：{"intent": "<分类>", "confidence": <0到1的置信度>}"""


class IntentRouter:
    def __init__(self, model: BaseChatModel | None = None, threshold: float | None = None):
        self.model = model or build_llm(settings, role="router")
        self.threshold = (
            threshold if threshold is not None else settings.router_confidence_threshold
        )

    @staticmethod
    def glossary_intent(message: str) -> dict | None:
        """词表硬分类：FAQ 词 → faq_query，户型词 → property_query；无命中返回 None。"""
        kinds = {hit["kind"] for hit in get_glossary().normalize(message)}
        if "faq" in kinds:
            return {"intent": "faq_query", "confidence": 1.0, "fallback": False, "glossary": True}
        if "layout" in kinds:
            return {"intent": "property_query", "confidence": 1.0, "fallback": False, "glossary": True}
        return None

    @staticmethod
    def location_intent(message: str) -> dict | None:
        """位置问句硬分类：「<短名词>在哪/哪里/什么位置」属楼栋地址查询（房源地址由楼栋承载）。"""
        if re.fullmatch(
            r"[\u4e00-\u9fa5A-Za-z0-9·]{1,12}在(?:哪个位置|哪|哪里|哪儿|什么地方|什么位置)(?:里)?",
            message.strip(),
        ):
            return {"intent": "building_query", "confidence": 1.0, "fallback": False, "location": True}
        return None

    def route(self, message: str, trace=NULL_TRACE) -> dict:
        # 词表命中为硬约束：FAQ 词与户型词机械定意图，不走模型，省一次调用且分类稳定
        hit = self.glossary_intent(message)
        if hit is not None:
            return hit
        # 位置问句机械定楼栋查询：地址信息只在楼栋表，路由错到房源查询会因证据无地址而拒答
        hit = self.location_intent(message)
        if hit is not None:
            return hit
        raw = self._ask(message, trace=trace)
        parsed = self._parse(raw)
        if parsed is None or parsed.get("confidence", 0) < self.threshold:
            return {"intent": "faq_query", "confidence": parsed["confidence"] if parsed else 0.0,
                    "fallback": True}
        return {"intent": parsed["intent"], "confidence": parsed["confidence"], "fallback": False}

    def _ask(self, message: str, trace=NULL_TRACE) -> str:
        model_name = getattr(self.model, "model_name", None) or settings.active_model
        prompt = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": message}]
        with trace.llm("router", model_name, prompt) as span:
            response = self.model.invoke(
                [("system", SYSTEM_PROMPT), ("user", message)]
            )
            content = response.content
            if not isinstance(content, str):
                content = "".join(str(part) for part in content)
            span["completion"] = content
            span["usage"] = usage_of(response)
        return span["completion"]

    @staticmethod
    def _parse(raw: str) -> dict | None:
        text = re.sub(r"```(?:json)?", "", raw).strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if data.get("intent") not in INTENTS:
            return None
        try:
            data["confidence"] = float(data.get("confidence", 0))
        except (TypeError, ValueError):
            return None
        return data


def route_intent_node(state: ChatState) -> dict:
    message = _last_user_text(state)
    router = IntentRouter()
    result = router.route(message)
    logger.info("intent=%s confidence=%.2f fallback=%s", result["intent"], result["confidence"], result["fallback"])
    return {"intent": result["intent"], "guard_flags": {"intent_fallback": result["fallback"]}}


def _last_user_text(state: ChatState) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, dict):
            role = msg.get("role") or msg.get("type")
            if role == "human" or msg.get("type") == "human":
                return str(msg.get("content", ""))
        else:
            msg_type = getattr(msg, "type", "")
            if msg_type == "human":
                return str(getattr(msg, "content", ""))
    return ""
