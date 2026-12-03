"""config/agent.yaml 加载器：默认值、yaml 覆盖、env 优先级、非法回退告警。"""

import logging

import pytest

from guoxia_ai.config import _AGENT_CONFIG_DEFAULTS, load_agent_yaml, load_settings


def _get(overrides: dict | None = None) -> callable:
    base = {"AGENT_CONFIG_FILE": ""}
    base.update(overrides or {})
    return base.get


def test_defaults_when_no_file(tmp_path, caplog):
    cfg = load_agent_yaml(_get({"AGENT_CONFIG_FILE": str(tmp_path / "none.yaml")}))
    assert cfg == _AGENT_CONFIG_DEFAULTS
    assert any("配置文件不存在" in r.message for r in caplog.records)


def test_yaml_overrides_defaults(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(
        "agent:\n  max_rounds: 5\nrerank:\n  top_n: 2\nllm:\n  synthesize_temperature: 0.1\n",
        encoding="utf-8",
    )
    cfg = load_agent_yaml(_get({"AGENT_CONFIG_FILE": str(path)}))
    assert cfg["agent_max_rounds"] == 5
    assert cfg["rerank_top_n"] == 2
    assert cfg["synthesize_temperature"] == 0.1
    assert cfg["retrieval_k"] == _AGENT_CONFIG_DEFAULTS["retrieval_k"]


def test_invalid_yaml_falls_back_to_defaults(tmp_path, caplog):
    path = tmp_path / "agent.yaml"
    path.write_text("agent: [unclosed", encoding="utf-8")
    cfg = load_agent_yaml(_get({"AGENT_CONFIG_FILE": str(path)}))
    assert cfg == _AGENT_CONFIG_DEFAULTS
    assert any("解析失败" in r.message for r in caplog.records)


def test_out_of_range_value_falls_back_with_warning(tmp_path, caplog):
    path = tmp_path / "agent.yaml"
    path.write_text("agent:\n  max_rounds: 99\n", encoding="utf-8")
    cfg = load_agent_yaml(_get({"AGENT_CONFIG_FILE": str(path)}))
    assert cfg["agent_max_rounds"] == _AGENT_CONFIG_DEFAULTS["agent_max_rounds"]
    assert any("越界" in r.message for r in caplog.records)


def test_non_dict_top_level_falls_back(tmp_path, caplog):
    path = tmp_path / "agent.yaml"
    path.write_text("- just\n- a\n- list\n", encoding="utf-8")
    cfg = load_agent_yaml(_get({"AGENT_CONFIG_FILE": str(path)}))
    assert cfg == _AGENT_CONFIG_DEFAULTS
    assert any("顶层" in r.message for r in caplog.records)


def test_env_overrides_yaml(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("agent:\n  max_rounds: 5\n", encoding="utf-8")
    settings = load_settings(
        {"AGENT_CONFIG_FILE": str(path), "AGENT_MAX_ROUNDS": "7", "RERANK_TOP_N": "4"}
    )
    assert settings.agent_max_rounds == 7  # env 优先
    assert settings.rerank_top_n == 4
    assert settings.retrieval_k == _AGENT_CONFIG_DEFAULTS["retrieval_k"]


def test_settings_loads_without_env():
    settings = load_settings({})
    assert settings.agent_max_rounds == _AGENT_CONFIG_DEFAULTS["agent_max_rounds"]
    assert settings.retrieval_k == _AGENT_CONFIG_DEFAULTS["retrieval_k"]
    assert 0.0 <= settings.synthesize_temperature <= 1.0


def test_eval_defaults(tmp_path):
    cfg = load_agent_yaml(_get({"AGENT_CONFIG_FILE": str(tmp_path / "none.yaml")}))
    assert cfg["eval_generator_model"] == "qwen-plus"
    assert cfg["eval_answer_model"] == "deepseek-chat"
    assert cfg["eval_judge_model"] == "qwen-plus"
    assert cfg["eval_judge_count"] == 2
    assert cfg["eval_judge_threshold"] == 7
    settings = load_settings({})
    assert settings.eval_generator_model == "qwen-plus"
    assert settings.eval_answer_model == "deepseek-chat"
    assert settings.eval_judge_model == "qwen-plus"
    assert settings.eval_judge_count == 2
    assert settings.eval_judge_threshold == 7


def test_eval_yaml_and_env_override(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text(
        "eval:\n  judge_count: 3\n  judge_threshold: 8\n  answer_model: qwen-plus\n",
        encoding="utf-8",
    )
    cfg = load_agent_yaml(_get({"AGENT_CONFIG_FILE": str(path)}))
    assert cfg["eval_judge_count"] == 3
    assert cfg["eval_judge_threshold"] == 8
    assert cfg["eval_answer_model"] == "qwen-plus"
    assert cfg["eval_generator_model"] == _AGENT_CONFIG_DEFAULTS["eval_generator_model"]

    settings = load_settings(
        {"AGENT_CONFIG_FILE": str(path), "EVAL_JUDGE_COUNT": "4"}
    )
    assert settings.eval_judge_count == 4  # env 优先
    assert settings.eval_judge_threshold == 8


def test_eval_out_of_range_falls_back(tmp_path, caplog):
    path = tmp_path / "agent.yaml"
    path.write_text("eval:\n  judge_count: 99\n  judge_threshold: 42\n", encoding="utf-8")
    cfg = load_agent_yaml(_get({"AGENT_CONFIG_FILE": str(path)}))
    assert cfg["eval_judge_count"] == _AGENT_CONFIG_DEFAULTS["eval_judge_count"]
    assert cfg["eval_judge_threshold"] == _AGENT_CONFIG_DEFAULTS["eval_judge_threshold"]
    assert sum("越界" in r.message for r in caplog.records) == 2


def test_no_warnings_for_valid_config(tmp_path, caplog):
    path = tmp_path / "agent.yaml"
    path.write_text("agent:\n  max_rounds: 3\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        load_agent_yaml(_get({"AGENT_CONFIG_FILE": str(path)}))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
