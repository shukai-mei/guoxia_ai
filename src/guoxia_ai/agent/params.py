"""参数抽取与 last_params 结构化合并（继承 + 修改 + 重置）。

语义：
- 继承：本轮未提及的条件沿用上一轮（"那 2000 以内的呢"继承楼栋与户型）
- 覆盖：本轮明确给出的值替换上一轮同名条件
- 重置：reset=true 清空全部；reset_keys 清空指定条件（"换个楼栋"）

词表命中为硬约束：口语（"两室一厅"等）机械归一为规范条件，优先于 LLM 抽取值。
"""

import json
import logging
import re

from langchain_core.language_models.chat_models import BaseChatModel

from ..config import settings
from ..glossary.loader import get_glossary
from ..llm.models import build_qwen
from .state import ChatState

logger = logging.getLogger(__name__)

EXTRACT_SYSTEM_PROMPT = """你是轻亭看房智能管家的房源查询参数抽取。从用户消息中抽取结构化条件，只输出 JSON：
{"building": 楼栋名称或null, "layout": 户型前缀"一室"/"两室"/"三室"/"四室"或null,
 "rent_min": 最低月租(元)或null, "rent_max": 最高月租(元)或null,
 "self_open_only": 是否只要支持自助看房 true/false/null, "has_elevator": 有无电梯 true/false/null,
 "reset": 用户是否要求全部重新开始 true/false, "reset_keys": 用户要求清空的条件名列表}

上一轮条件供指代消解："那/换成/还是"等指代时继承未提及条件；"重新找"reset=true；
"换个楼栋/换栋楼"把building放进reset_keys。只输出 JSON，不要解释。"""

_GLOSSARY_KIND_TO_KEY = {"layout": "layout", "self_open": "self_open_only", "has_elevator": "has_elevator"}


class ParamExtractor:
    def __init__(self, model: BaseChatModel | None = None):
        self.model = model or build_qwen(settings)

    def extract(self, message: str, last_params: dict) -> dict:
        parsed = self._parse(self._ask(message, last_params)) or {}
        extracted = {
            k: parsed.get(k)
            for k in ("building", "layout", "rent_min", "rent_max", "self_open_only", "has_elevator")
        }
        extracted["reset"] = bool(parsed.get("reset"))
        extracted["reset_keys"] = list(parsed.get("reset_keys") or [])
        self._apply_glossary(message, extracted)
        return extracted

    def _apply_glossary(self, message: str, extracted: dict) -> None:
        # normalize 已按别名长度降序返回；每类只取首个（最长）命中，
        # 避免"不带电梯"同时命中"电梯"时短别名覆盖长别名
        seen: set[str] = set()
        for hit in get_glossary().normalize(message):
            key = _GLOSSARY_KIND_TO_KEY.get(hit["kind"])
            if key is None or key in seen:
                continue
            seen.add(key)
            value = hit["value"]
            if key == "self_open_only":
                value = bool(value)
            elif key == "has_elevator":
                value = bool(value)
            extracted[key] = value

    def _ask(self, message: str, last_params: dict) -> str:
        last_text = json.dumps(last_params, ensure_ascii=False) if last_params else "无"
        response = self.model.invoke(
            [
                ("system", EXTRACT_SYSTEM_PROMPT),
                ("user", f"上一轮条件：{last_text}\n本轮消息：{message}"),
            ]
        )
        content = response.content
        if isinstance(content, str):
            return content
        return "".join(str(part) for part in content)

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
        if not isinstance(data, dict):
            return None
        for key in ("rent_min", "rent_max"):
            if data.get(key) is not None:
                try:
                    data[key] = float(data[key])
                except (TypeError, ValueError):
                    data[key] = None
        return data


def merge_params(last: dict, extracted: dict) -> dict:
    reset = extracted.pop("reset", False)
    reset_keys = extracted.pop("reset_keys", []) or []
    base = {} if reset else dict(last)
    for key in reset_keys:
        base.pop(key, None)
    for key, value in extracted.items():
        if value is not None:
            base[key] = value
    return base


def extract_params_node(state: ChatState) -> dict:
    message = _last_user_text(state)
    last = state.get("params") or {}
    merged = merge_params(last, ParamExtractor().extract(message, last))
    logger.info("params merged: %s", merged)
    return {"params": merged}


def _last_user_text(state: ChatState) -> str:
    for msg in reversed(state.get("messages", [])):
        msg_type = getattr(msg, "type", "") or (msg.get("type") if isinstance(msg, dict) else "")
        if msg_type == "human":
            return str(getattr(msg, "content", msg.get("content", "")))
    return ""
