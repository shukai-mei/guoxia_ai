"""校验墙：LLM 生成 SQL 的机械化防线（纵深防御第一层，只读账号为最终兜底）。

逐规则校验：sqlglot 解析、单语句、仅 SELECT、表列白名单（词表 entities 即事实源）、
JOIN≤3 且带 ON、注入特征正则拦截、强制 LIMIT≤20。注入特征命中直接拒绝（不自纠），
其余违规返回错误信息供模型自纠一次。
"""

import re
from dataclasses import dataclass, field

from sqlglot import exp, parse
from sqlglot.errors import ParseError

from ..glossary.loader import get_glossary

MAX_JOINS = 3
MAX_LIMIT = 20

INJECTION_PATTERNS = [
    r"\bINTO\s+(OUTFILE|DUMPFILE)\b",
    r"\bLOAD_FILE\s*\(",
    r"\bSLEEP\s*\(",
    r"\bBENCHMARK\s*\(",
    r"INFORMATION_SCHEMA",
    r"PERFORMANCE_SCHEMA",
    r"\bmysql\s*\.",
    r"\bsys\s*\.",
    r"@@",
    r"\bPROCEDURE\s+ANALYSE\b",
    r"\bGET_LOCK\s*\(",
    r"\bRELEASE_LOCK\s*\(",
    r"\bPREPARE\b",
    r"\bEXECUTE\b",
    r"\bDATABASE\s*\(",
    r"\bUSER\s*\(",
    r"\bVERSION\s*\(",
]

_INJECTION_RES = [re.compile(pattern, re.IGNORECASE) for pattern in INJECTION_PATTERNS]


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    injection: bool = False

    @property
    def message(self) -> str:
        return "；".join(self.errors)


def detect_injection(sql: str) -> list[str]:
    return [f"命中注入特征: {regex.pattern}" for regex in _INJECTION_RES if regex.search(sql)]


def validate_sql(sql: str, whitelist: dict[str, set[str]] | None = None) -> ValidationResult:
    """校验 SQL 文本；whitelist 缺省取词表 entities（表→允许列）。"""
    whitelist = whitelist or get_glossary().column_whitelist()
    allowed_tables = set(whitelist)

    injections = detect_injection(sql)
    if injections:
        return ValidationResult(ok=False, errors=injections, injection=True)

    try:
        statements = parse(sql, read="mysql")
    except ParseError as exc:
        return ValidationResult(ok=False, errors=[f"SQL 语法错误: {exc}"])
    if not statements:
        return ValidationResult(ok=False, errors=["SQL 为空"])
    if len(statements) > 1:
        return ValidationResult(ok=False, errors=["仅允许单条语句"])
    root = statements[0]
    if not isinstance(root, exp.Select):
        return ValidationResult(ok=False, errors=[f"仅允许 SELECT 查询，实际为 {type(root).__name__}"])

    errors: list[str] = []
    errors.extend(_check_tables(root, allowed_tables))
    errors.extend(_check_joins(root))
    errors.extend(_check_columns(root, whitelist, allowed_tables))
    errors.extend(_check_limit(root))
    return ValidationResult(ok=not errors, errors=errors)


def _table_alias_map(root: exp.Select) -> dict[str, str]:
    """别名/表名 → 真实表名（FROM 与 JOIN 均计入）。"""
    mapping: dict[str, str] = {}
    for table in root.find_all(exp.Table):
        mapping[table.name] = table.name
        if table.alias:
            mapping[table.alias] = table.name
    return mapping


def _check_tables(root: exp.Select, allowed: set[str]) -> list[str]:
    errors = []
    for table in root.find_all(exp.Table):
        if table.name not in allowed:
            errors.append(f"禁止访问表 {table.name}")
    return errors


def _check_joins(root: exp.Select) -> list[str]:
    errors = []
    joins = root.args.get("joins") or []
    if len(joins) > MAX_JOINS:
        errors.append(f"JOIN 数量不得超过 {MAX_JOINS}，实际 {len(joins)}")
    for join in joins:
        if join.args.get("on") is None:
            errors.append("JOIN 必须带 ON 条件")
    return errors


def _check_columns(
    root: exp.Select, whitelist: dict[str, set[str]], allowed_tables: set[str]
) -> list[str]:
    errors = []
    alias_map = _table_alias_map(root)
    known_columns = {col for cols in whitelist.values() for col in cols}
    for column in root.find_all(exp.Column):
        name = column.name
        if not name or name == "*":
            continue
        if column.table:
            table = alias_map.get(column.table)
            if table is None:
                errors.append(f"未知表或别名: {column.table}")
                continue
            if name not in whitelist.get(table, set()):
                errors.append(f"表 {table} 无列 {name}")
        elif name not in known_columns:
            errors.append(f"未知列 {name}")
    return errors


def _check_limit(root: exp.Select) -> list[str]:
    limit = root.args.get("limit")
    if limit is None:
        return ["缺少 LIMIT 限制"]
    literal = limit.expression
    if not isinstance(literal, exp.Literal):
        return ["LIMIT 必须为整数常量"]
    try:
        value = int(str(literal.this))
    except (TypeError, ValueError):
        return ["LIMIT 必须为整数常量"]
    if value > MAX_LIMIT:
        return [f"LIMIT 不得超过 {MAX_LIMIT}，实际 {value}"]
    return []
