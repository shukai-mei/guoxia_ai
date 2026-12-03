import logging
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _as_bool(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _as_int(value, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _as_float(value, default: float = 0.0) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


_AGENT_CONFIG_DEFAULTS = {
    "agent_max_rounds": 3,
    "retrieval_k": 8,
    "retrieval_min_similarity": 0.5,
    "rerank_top_n": 3,
    "synthesize_temperature": 0.3,
    "planner_temperature": 0.2,
    "eval_generator_model": "qwen-plus",
    "eval_answer_model": "deepseek-chat",
    "eval_judge_model": "qwen-plus",
    "eval_judge_count": 2,
    "eval_judge_threshold": 7,
}

# (yaml 路径, 目标键, 转换器, 取值区间)
_AGENT_CONFIG_MAP = (
    (("agent", "max_rounds"), "agent_max_rounds", _as_int, (1, 10)),
    (("retrieval", "k"), "retrieval_k", _as_int, (1, 50)),
    (("retrieval", "min_similarity"), "retrieval_min_similarity", _as_float, (0.0, 1.0)),
    (("rerank", "top_n"), "rerank_top_n", _as_int, (1, 20)),
    (("llm", "synthesize_temperature"), "synthesize_temperature", _as_float, (0.0, 1.0)),
    (("llm", "planner_temperature"), "planner_temperature", _as_float, (0.0, 1.0)),
    (("eval", "generator_model"), "eval_generator_model", str, None),
    (("eval", "answer_model"), "eval_answer_model", str, None),
    (("eval", "judge_model"), "eval_judge_model", str, None),
    (("eval", "judge_count"), "eval_judge_count", _as_int, (1, 4)),
    (("eval", "judge_threshold"), "eval_judge_threshold", _as_float, (0.0, 10.0)),
)


def _default_agent_config_path() -> Path:
    return _REPO_ROOT / "config" / "agent.yaml"


def load_agent_yaml(get=None) -> dict:
    """读取调优参数配置文件；缺失/非法/越界回退默认值并记录告警，绝不抛错。"""
    get = get or os.environ.get
    cfg = dict(_AGENT_CONFIG_DEFAULTS)
    path = Path(get("AGENT_CONFIG_FILE") or str(_default_agent_config_path()))
    if not path.is_file():
        logger.warning("agent 配置文件不存在，全部使用默认值: %s", path)
        return cfg
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, OSError) as exc:
        logger.warning("agent 配置文件解析失败，全部使用默认值: %s (%s)", path, exc)
        return cfg
    if not isinstance(data, dict):
        logger.warning("agent 配置文件顶层不是映射，全部使用默认值: %s", path)
        return cfg
    for (section, key), target, cast, bounds in _AGENT_CONFIG_MAP:
        section_data = data.get(section)
        if not isinstance(section_data, dict):
            continue
        value = section_data.get(key)
        if value is None:
            continue
        try:
            converted = cast(value)
        except (TypeError, ValueError):
            logger.warning(
                "agent 配置 %s.%s=%r 非法，回退默认值 %r", section, key, value, cfg[target]
            )
            continue
        if bounds is not None and not (bounds[0] <= converted <= bounds[1]):
            logger.warning(
                "agent 配置 %s.%s=%r 越界，回退默认值 %r", section, key, value, cfg[target]
            )
            continue
        cfg[target] = converted
    return cfg


@dataclass(frozen=True)
class Settings:
    app_env: str
    llm_provider: str
    dashscope_api_key: str
    dashscope_base_url: str
    qwen_primary_model: str
    qwen_router_model: str
    deepseek_api_key: str
    deepseek_base_url: str
    deepseek_model: str
    mysql_readonly_dsn: str
    center_base_url: str
    center_internal_token: str
    free_sql_enabled: bool
    router_confidence_threshold: float
    kb_min_similarity: float
    kb_sync_interval_minutes: int
    daily_cost_cap: int
    single_turn_token_cap: int
    history_token_budget: int
    recent_rounds: int
    session_max_rounds: int
    session_ttl_days: int
    semantic_cache_enabled: bool
    trace_enabled: bool
    sql_promotion_threshold_count: int
    sql_promotion_pass_rate: float
    data_dir: str
    embedding_model_dir: str
    agent_max_rounds: int
    retrieval_k: int
    rerank_top_n: int
    synthesize_temperature: float
    planner_temperature: float
    eval_generator_model: str
    eval_answer_model: str
    eval_judge_model: str
    eval_judge_count: int
    eval_judge_threshold: float

    @property
    def active_model(self) -> str:
        """当前提供方的主模型名（SSE meta 事件展示用）。"""
        return self.deepseek_model if self.llm_provider == "deepseek" else self.qwen_primary_model


def load_settings(env=None) -> Settings:
    get = (env or os.environ).get
    yaml_cfg = load_agent_yaml(get)
    return Settings(
        app_env=get("APP_ENV", "DAILY"),
        llm_provider=get("LLM_PROVIDER", "qwen").strip().lower(),
        dashscope_api_key=get("DASHSCOPE_API_KEY", ""),
        dashscope_base_url=get(
            "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ),
        qwen_primary_model=get("QWEN_PRIMARY_MODEL", "qwen-plus"),
        qwen_router_model=get("QWEN_ROUTER_MODEL", "qwen-turbo"),
        deepseek_api_key=get("DEEPSEEK_API_KEY", ""),
        deepseek_base_url=get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        deepseek_model=get("DEEPSEEK_MODEL", "deepseek-chat"),
        mysql_readonly_dsn=get("MYSQL_READONLY_DSN", ""),
        center_base_url=get("CENTER_BASE_URL", ""),
        center_internal_token=get("CENTER_INTERNAL_TOKEN", ""),
        free_sql_enabled=_as_bool(get("FREE_SQL_ENABLED", "false")),
        router_confidence_threshold=_as_float(
            get("ROUTER_CONFIDENCE_THRESHOLD", "0.6")
        ),
        kb_min_similarity=_as_float(
            get("KB_MIN_SIMILARITY", yaml_cfg["retrieval_min_similarity"])
        ),
        kb_sync_interval_minutes=_as_int(get("KB_SYNC_INTERVAL_MINUTES", "5")),
        daily_cost_cap=_as_int(get("DAILY_COST_CAP", "0")),
        single_turn_token_cap=_as_int(get("SINGLE_TURN_TOKEN_CAP", "4000")),
        history_token_budget=_as_int(get("HISTORY_TOKEN_BUDGET", "2000")),
        recent_rounds=_as_int(get("RECENT_ROUNDS", "10")),
        session_max_rounds=_as_int(get("SESSION_MAX_ROUNDS", "30")),
        session_ttl_days=_as_int(get("SESSION_TTL_DAYS", "7")),
        semantic_cache_enabled=_as_bool(get("SEMANTIC_CACHE_ENABLED", "false")),
        trace_enabled=_as_bool(get("TRACE_ENABLED", "true")),
        sql_promotion_threshold_count=_as_int(get("SQL_PROMOTION_THRESHOLD_COUNT", "10")),
        sql_promotion_pass_rate=_as_float(get("SQL_PROMOTION_PASS_RATE", "0.9")),
        data_dir=get("DATA_DIR", "data"),
        embedding_model_dir=get(
            "EMBEDDING_MODEL_DIR",
            str(_REPO_ROOT / "models" / "bge-small-zh-v1.5"),
        ),
        agent_max_rounds=_as_int(get("AGENT_MAX_ROUNDS", yaml_cfg["agent_max_rounds"])),
        retrieval_k=_as_int(get("RETRIEVAL_K", yaml_cfg["retrieval_k"])),
        rerank_top_n=_as_int(get("RERANK_TOP_N", yaml_cfg["rerank_top_n"])),
        synthesize_temperature=_as_float(
            get("SYNTHESIZE_TEMPERATURE", yaml_cfg["synthesize_temperature"])
        ),
        planner_temperature=_as_float(
            get("PLANNER_TEMPERATURE", yaml_cfg["planner_temperature"])
        ),
        eval_generator_model=get(
            "EVAL_GENERATOR_MODEL", yaml_cfg["eval_generator_model"]
        ),
        eval_answer_model=get("EVAL_ANSWER_MODEL", yaml_cfg["eval_answer_model"]),
        eval_judge_model=get("EVAL_JUDGE_MODEL", yaml_cfg["eval_judge_model"]),
        eval_judge_count=_as_int(
            get("EVAL_JUDGE_COUNT", yaml_cfg["eval_judge_count"])
        ),
        eval_judge_threshold=_as_float(
            get("EVAL_JUDGE_THRESHOLD", yaml_cfg["eval_judge_threshold"])
        ),
    )


settings = load_settings()
