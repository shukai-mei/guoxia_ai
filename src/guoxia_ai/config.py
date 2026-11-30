import os
from dataclasses import dataclass
from pathlib import Path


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
    sql_promotion_threshold_count: int
    sql_promotion_pass_rate: float
    data_dir: str
    embedding_model_dir: str

    @property
    def active_model(self) -> str:
        """当前提供方的主模型名（SSE meta 事件展示用）。"""
        return self.deepseek_model if self.llm_provider == "deepseek" else self.qwen_primary_model


def load_settings(env=None) -> Settings:
    get = (env or os.environ).get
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
        kb_min_similarity=_as_float(get("KB_MIN_SIMILARITY", "0.5")),
        kb_sync_interval_minutes=_as_int(get("KB_SYNC_INTERVAL_MINUTES", "5")),
        daily_cost_cap=_as_int(get("DAILY_COST_CAP", "0")),
        single_turn_token_cap=_as_int(get("SINGLE_TURN_TOKEN_CAP", "4000")),
        history_token_budget=_as_int(get("HISTORY_TOKEN_BUDGET", "2000")),
        recent_rounds=_as_int(get("RECENT_ROUNDS", "10")),
        session_max_rounds=_as_int(get("SESSION_MAX_ROUNDS", "30")),
        session_ttl_days=_as_int(get("SESSION_TTL_DAYS", "7")),
        semantic_cache_enabled=_as_bool(get("SEMANTIC_CACHE_ENABLED", "false")),
        sql_promotion_threshold_count=_as_int(get("SQL_PROMOTION_THRESHOLD_COUNT", "10")),
        sql_promotion_pass_rate=_as_float(get("SQL_PROMOTION_PASS_RATE", "0.9")),
        data_dir=get("DATA_DIR", "data"),
        embedding_model_dir=get(
            "EMBEDDING_MODEL_DIR",
            str(Path(__file__).resolve().parents[2] / "models" / "bge-small-zh-v1.5"),
        ),
    )


settings = load_settings()
