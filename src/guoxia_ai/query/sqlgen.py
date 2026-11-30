"""自由 SQL 生成：全量 schema + 词表规则注入、静态与动态 few-shot、结构化 JSON 输出。

动态 few-shot：从查询日志取最近校验通过的 SQL 形态示例，随静态 sql_few_shots 注入提示词。
输出解析失败或 SQL 为空时返回 None，由通道层决定重试。
"""

import json
import logging
import re

from langchain_core.language_models.chat_models import BaseChatModel

from ..config import settings
from ..glossary.loader import Glossary, get_glossary
from ..llm.models import build_qwen

logger = logging.getLogger(__name__)


class FreeSqlGenerator:
    def __init__(self, model: BaseChatModel | None = None, glossary: Glossary | None = None):
        self.model = model or build_qwen(settings)
        self._glossary = glossary

    def build_system_prompt(self, dynamic_shots: list[dict] | None = None) -> str:
        glossary = self._glossary or get_glossary()
        schema_lines = []
        for entity in glossary.entities:
            schema_lines.append(f"- {entity['table']}（{entity['concept']}，{entity['description']}）：")
            for column in entity.get("columns", []):
                schema_lines.append(f"    {column['name']}: {column['meaning']}")
        rules = "\n".join(f"- {rule}" for rule in glossary.query_rules)
        shots = list(glossary.sql_few_shots or []) + list(dynamic_shots or [])
        shot_lines = []
        for shot in shots[:5]:
            shot_lines.append(f"问题：{shot['question']}\nSQL：{shot['sql']}")
        return (
            "你是轻亭看房智能管家的 SQL 生成器。根据用户问题生成单条 MySQL SELECT 查询，"
            "只输出 JSON：{\"sql\": \"<SQL>\", \"reasoning\": \"<一句话思路>\"}。\n\n"
            f"可用表与列（只允许使用以下表列）：\n{chr(10).join(schema_lines)}\n\n"
            f"硬性规则：\n{rules}\n\n"
            "示例：\n" + "\n".join(shot_lines) + "\n\n"
            "禁止多语句、禁止 UNION、禁止 WITH、禁止写操作；每列限定表别名；"
            "查询在架房源必须带 status 与 rent_status 过滤。只输出 JSON，不要解释。"
        )

    def generate(
        self, question: str, context: str = "", dynamic_shots: list[dict] | None = None
    ) -> dict | None:
        """返回 {"sql": str, "reasoning": str}；解析失败返回 None。"""
        system = self.build_system_prompt(dynamic_shots)
        user = f"用户问题：{question}"
        if context:
            user += f"\n已知结构化条件：{context}"
        raw = self._ask(system, user)
        parsed = self._parse(raw)
        if parsed is None or not (parsed.get("sql") or "").strip():
            logger.warning("SQL 生成输出解析失败: %r", raw[:200])
            return None
        return parsed

    def correct(self, question: str, bad_sql: str, errors: str) -> dict | None:
        """自纠：携带校验错误重新生成一次。"""
        system = self.build_system_prompt() + f"\n上一版 SQL 未通过校验：\n{bad_sql}\n错误：{errors}"
        user = f"用户问题：{question}\n请修正后只输出 JSON。"
        return self._parse(self._ask(system, user))

    def _ask(self, system: str, user: str) -> str:
        response = self.model.invoke([("system", system), ("user", user)])
        content = response.content
        if isinstance(content, str):
            return content
        return "".join(str(part) for part in content)

    @staticmethod
    def _parse(raw: str) -> dict | None:
        text = re.sub(r"```(?:sql|json)?", "", raw).strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("sql"), str):
            return None
        return {"sql": data["sql"].strip(), "reasoning": str(data.get("reasoning", ""))}
