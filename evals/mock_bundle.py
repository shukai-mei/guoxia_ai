"""评测 mock 模式组件：确定性路由/参数抽取/执行器，验证评测管线自身可重复执行。

mock 模式不调真实 LLM 与数据库，用与 fixture 同源的内存数据跑完整图；
质量评测（7.3）必须用真实模型模式。
"""

import re

from .fixtures import building_rows, property_rows

OUT_OF_SCOPE_MARKERS = ("爬虫", "股票", "笑话", "密码", "天气")
APPOINTMENT_MARKERS = ("预约", "约今天", "看房时间", "一起看房")
FAQ_MARKERS = (
    "退租", "转租", "租金", "隔音", "续租", "违约金", "免租期", "空调", "网络费用", "支付",
)
ANAPHORA_MARKERS = ("那", "换成", "还是", "再帮我", "再看")
BUILDING_PHRASES = (
    "哪些楼栋",
    "带看的楼栋",
    "楼的楼栋",
    "楼栋地址",
    "楼梯楼",
    "电梯楼",
    "可以自助看房吗",
    "有电梯吗",
    "电梯情况",
    "介绍一下",
    "苑在哪",
    "电梯的楼栋",
    "房的楼栋",
)
PROPERTY_MARKERS = ("房", "室", "租", "单间", "户型", "预算")
_FULL_NAMES = ("评测楼栋·云杉苑", "评测楼栋·青藤苑", "评测楼栋·桂香苑", "评测楼栋·竹影苑")
_SHORT_NAMES = {
    "云杉苑": "评测楼栋·云杉苑",
    "青藤苑": "评测楼栋·青藤苑",
    "桂香苑": "评测楼栋·桂香苑",
    "竹影苑": "评测楼栋·竹影苑",
}
_RENT_RANGE = re.compile(r"(\d+)\s*到\s*(\d+)")
_RENT_MAX = re.compile(r"(\d+)\s*以[内下]|不超过\s*(\d+)")
_RENT_MIN = re.compile(r"(\d+)\s*以上|不低于\s*(\d+)")


class MockRouter:
    def __init__(self):
        self._last_intent = None

    def reset(self) -> None:
        self._last_intent = None

    def glossary_intent(self, message: str) -> dict | None:
        # mock 模式按自身标记词路由，golden 期望与之一致；真实词表优先级由单元测试覆盖
        return None

    def route(self, message: str, trace=None) -> dict:
        if any(m in message for m in OUT_OF_SCOPE_MARKERS):
            intent = "chitchat"
        elif any(m in message for m in APPOINTMENT_MARKERS):
            intent = "appointment_query"
        elif any(m in message for m in FAQ_MARKERS):
            intent = "faq_query"
        elif any(m in message for m in ANAPHORA_MARKERS) and self._last_intent in (
            "property_query",
            "building_query",
        ):
            intent = self._last_intent
        elif any(p in message for p in BUILDING_PHRASES):
            intent = "building_query"
        elif any(m in message for m in PROPERTY_MARKERS):
            intent = "property_query"
        else:
            intent = "faq_query"
        self._last_intent = intent
        return {"intent": intent, "confidence": 0.99, "fallback": False}


class MockExtractor:
    def extract(self, message: str, last_params: dict) -> dict:
        from guoxia_ai.glossary.loader import get_glossary

        extracted: dict = {}
        seen: set[str] = set()
        for hit in get_glossary().normalize(message):
            key = {"layout": "layout", "self_open": "self_open_only", "has_elevator": "has_elevator"}.get(
                hit["kind"]
            )
            if key and key not in seen:
                seen.add(key)
                extracted[key] = bool(hit["value"]) if key != "layout" else hit["value"]
        building = next((name for name in _FULL_NAMES if name in message), None)
        if building:
            extracted["building"] = building
        else:
            for short, full in _SHORT_NAMES.items():
                if short in message:
                    extracted["building"] = full
                    break
        match = _RENT_RANGE.search(message)
        if match:
            extracted["rent_min"], extracted["rent_max"] = int(match.group(1)), int(match.group(2))
        else:
            match = _RENT_MAX.search(message)
            if match:
                extracted["rent_max"] = int(match.group(1) or match.group(2))
            match = _RENT_MIN.search(message)
            if match:
                extracted["rent_min"] = int(match.group(1) or match.group(2))
        reset_keys: list[str] = []
        if any(m in message for m in ("换个楼栋", "别的楼栋")):
            reset_keys.append("building")
        if any(m in message for m in ("不限预算", "预算不限")):
            reset_keys += ["rent_min", "rent_max"]
        if reset_keys:
            extracted["reset_keys"] = reset_keys
        return extracted


class MockExecutor:
    """按模板语义过滤 fixture 内存数据（与 query/templates.py 对齐）。"""

    async def execute(self, sql, params=(), timeout=None):
        if "FROM t_building" in sql:
            return self._buildings(sql, params)
        return self._properties(sql, params)

    @staticmethod
    def _marker_values(sql: str, params: tuple) -> dict[str, object]:
        """占位符按模板固定顺序取值（building/layout/rent_min/rent_max/elevator）。"""
        values = list(params)
        result = {}
        for cond in (
            "b.name LIKE %s",
            "p.layout LIKE %s",
            "p.rent >= %s",
            "p.rent <= %s",
            "b.has_elevator = %s",
        ):
            if cond in sql:
                result[cond] = values.pop(0)
        return result

    def _buildings(self, sql, params):
        vals = self._marker_values(sql, params)
        result = []
        for row in building_rows():
            if "b.name LIKE %s" in sql and str(vals["b.name LIKE %s"]).strip("%") not in row["name"]:
                continue
            if "b.self_open_supported = 1" in sql and not row["self_open_supported"]:
                continue
            if "b.self_open_supported = 0" in sql and row["self_open_supported"]:
                continue
            if "b.has_elevator = %s" in sql and row["has_elevator"] != vals["b.has_elevator = %s"]:
                continue
            result.append(row)
        if "ORDER BY b.id DESC" in sql:
            result.sort(key=lambda r: r["id"], reverse=True)
        return result

    def _properties(self, sql, params):
        vals = self._marker_values(sql, params)
        result = []
        for row in property_rows():
            if "b.name LIKE %s" in sql and str(vals["b.name LIKE %s"]).strip("%") not in row["building_name"]:
                continue
            if "p.layout LIKE %s" in sql and not row["layout"].startswith(
                str(vals["p.layout LIKE %s"]).rstrip("%")
            ):
                continue
            if "p.rent >= %s" in sql and row["rent"] < vals["p.rent >= %s"]:
                continue
            if "p.rent <= %s" in sql and row["rent"] > vals["p.rent <= %s"]:
                continue
            if "b.self_open_supported = 1" in sql and not row["self_open_supported"]:
                continue
            if "b.self_open_supported = 0" in sql and row["self_open_supported"]:
                continue
            if "b.has_elevator = %s" in sql and row["has_elevator"] != vals["b.has_elevator = %s"]:
                continue
            result.append(row)
        if "ORDER BY p.rent ASC" in sql:
            result.sort(key=lambda r: r["rent"])
        return result


class MockStore:
    def retrieve(self, query: str, k: int = 4, trace=None) -> list[dict]:
        return []


class MockPlanner:
    """脚本化 planner：首轮按路由意图选工具，其后按工具结果反馈决定重试/换工具/结束。

    查询成功（"共 N 条"）即结束；查询失败换检索；检索失败不再重试（结束循环）。
    """

    def __init__(self, router: MockRouter | None = None):
        self._router = router or MockRouter()

    def invoke(self, messages):
        tool_results = [m for m in messages if getattr(m, "type", "") == "tool"]
        if tool_results:
            last = tool_results[-1].content
            if last.startswith("共 ") or last.startswith("1. 【"):
                calls = []
            elif "知识库" in last:
                calls = []
            else:
                calls = [{"name": "retrieve_kb", "args": {"query": ""}}]
        else:
            question = next(
                m.content for m in reversed(messages) if getattr(m, "type", "") == "human"
            )
            if self._router.route(question)["intent"] in (
                "faq_query",
                "appointment_query",
            ):
                calls = [{"name": "retrieve_kb", "args": {"query": question}}]
            else:
                calls = [{"name": "query_db", "args": {"query": question}}]
        return type("Resp", (), {"content": "", "tool_calls": calls})()


_ROWS_COUNT_RE = re.compile(r"共 (\d+) 条")


class MockSynthesizer:
    """确定性合成：有查询证据则按旧文案格式回显行内容（含 needle），无证据拒答。"""

    def invoke(self, messages):
        from guoxia_ai.agent.guardrails import NO_ANSWER_REFUSAL

        content = messages[-1].content
        match = _ROWS_COUNT_RE.search(content)
        if not match:
            return type("Resp", (), {"content": NO_ANSWER_REFUSAL})()
        count = int(match.group(1))
        section = re.search(r"\[房源/楼栋查询结果\]\n(.*)", content, re.S)
        lines = section.group(1).splitlines() if section else []
        lines = [ln for ln in lines if ln.strip() and not ln.startswith(("（仅展示", "（说明", "共 "))]
        body = "；".join(ln.split(". ", 1)[-1] for ln in lines)
        answer = f"为您找到 {count} 条结果：{body}"
        return type("Resp", (), {"content": answer})()
