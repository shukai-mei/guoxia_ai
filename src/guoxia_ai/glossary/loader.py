"""领域词表（ontology-lite）加载与热更新。

词表结构见 glossary.yaml：entities（表→概念）、synonyms（口语→规范条件）、
query_rules（硬约束）、few_shots（参数抽取示例）。
热更新：按文件 mtime 判断，内容变化后下次读取自动重载，无需重启。
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

_DEFAULT_PATH = Path(__file__).parent / "glossary.yaml"


@dataclass
class Glossary:
    entities: list[dict] = field(default_factory=list)
    synonyms: dict[str, dict] = field(default_factory=dict)
    query_rules: list[str] = field(default_factory=list)
    few_shots: list[dict] = field(default_factory=list)
    sql_few_shots: list[dict] = field(default_factory=list)

    def normalize(self, text: str) -> list[dict]:
        """返回文本中命中的规范条件列表（长别名优先，避免子串误命中）。"""
        hits = []
        for alias in sorted(self.synonyms, key=len, reverse=True):
            if alias in text:
                hits.append(dict(self.synonyms[alias]))
        return hits

    def condition_of(self, alias: str) -> dict | None:
        cond = self.synonyms.get(alias)
        return dict(cond) if cond else None

    def column_whitelist(self) -> dict[str, set[str]]:
        """表→允许列白名单，供校验墙机械化引用（词表即 schema 事实源）。"""
        return {
            entity["table"]: {col["name"] for col in entity.get("columns", [])}
            for entity in self.entities
        }


def parse_glossary(raw: dict) -> Glossary:
    synonyms: dict[str, dict] = {}
    for entry in raw.get("synonyms", []):
        cond = {"kind": entry["kind"], "value": entry["value"]}
        for alias in entry["aliases"]:
            synonyms[alias] = cond
    return Glossary(
        entities=list(raw.get("entities", [])),
        synonyms=synonyms,
        query_rules=list(raw.get("query_rules", [])),
        few_shots=list(raw.get("few_shots", [])),
        sql_few_shots=list(raw.get("sql_few_shots", [])),
    )


class GlossaryLoader:
    def __init__(self, path: str | Path = _DEFAULT_PATH):
        self.path = Path(path)
        self._glossary = parse_glossary(self._read())
        self._mtime = self.path.stat().st_mtime

    def _read(self) -> dict:
        with open(self.path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def get(self) -> Glossary:
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            return self._glossary
        if mtime != self._mtime:
            self._glossary = parse_glossary(self._read())
            self._mtime = mtime
        return self._glossary


_loader = GlossaryLoader()


def get_glossary() -> Glossary:
    return _loader.get()
