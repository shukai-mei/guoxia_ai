import os
from dataclasses import dataclass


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
    data_dir: str


def load_settings(env=None) -> Settings:
    get = (env or os.environ).get
    return Settings(
        app_env=get("APP_ENV", "DAILY"),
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
        data_dir=get("DATA_DIR", "data"),
    )


settings = load_settings()
