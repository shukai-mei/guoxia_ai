"""评测回归脚本（mock 模式）行为验证：100/100 可重复、报告生成、篡改用例可检出。"""

import asyncio
import json
from unittest import mock

from evals import run_eval
from evals.loader import load_golden_set


def _run(tmp_path, argv_extra=()) -> int:
    return asyncio.run(
        run_eval.main(
            ["--mock", "--report", str(tmp_path / "report.json"), *argv_extra]
        )
    )


def _report(tmp_path) -> dict:
    return json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))


def test_mock_run_passes_100_percent(tmp_path):
    code = _run(tmp_path)
    report = _report(tmp_path)
    summary = report["summary"]
    assert code == 0
    assert summary["total"] == 100
    assert summary["passed"] == 100
    assert summary["pass_rate"] == 1.0
    assert summary["categories"] == {
        "property": {"total": 40, "passed": 40},
        "building": {"total": 15, "passed": 15},
        "faq": {"total": 30, "passed": 30},
        "appointment": {"total": 10, "passed": 10},
        "out_of_scope": {"total": 5, "passed": 5},
    }
    assert len(report["results"]) == 100
    assert all(r["passed"] for r in report["results"])


def test_mock_run_repeatable(tmp_path):
    assert _run(tmp_path) == 0
    first = _report(tmp_path)
    second_path = tmp_path / "report2.json"
    assert (
        asyncio.run(
            run_eval.main(
                ["--mock", "--report", str(second_path)]
            )
        )
        == 0
    )
    second = json.loads(second_path.read_text(encoding="utf-8"))
    assert [r["id"] for r in first["results"]] == [r["id"] for r in second["results"]]
    assert [r["passed"] for r in first["results"]] == [
        r["passed"] for r in second["results"]
    ]
    assert [r["answer"] for r in first["results"]] == [
        r["answer"] for r in second["results"]
    ]


def test_tampered_case_is_detected(tmp_path, monkeypatch):
    """篡改一条断言后回归必须失败并定位到该用例，证明校验不是走过场。"""
    cases = load_golden_set()
    target = next(c for c in cases if c["id"] == "property-001")
    original = target["expect"]
    target["expect"] = {"type": "refuse"}
    monkeypatch.setattr(run_eval, "load_golden_set", lambda: cases)
    try:
        code = _run(tmp_path, ["--min-pass-rate", "1.0"])
    finally:
        target["expect"] = original
    assert code == 1
    report = _report(tmp_path)
    failed = [r for r in report["results"] if not r["passed"]]
    assert [r["id"] for r in failed] == ["property-001"]
    assert report["summary"]["passed"] == 99
    assert report["summary"]["pass_rate"] < 1.0


def test_limit_runs_subset(tmp_path):
    code = _run(tmp_path, ["--limit", "5"])
    report = _report(tmp_path)
    assert code == 0
    assert report["summary"]["total"] == 5
    assert len(report["results"]) == 5


def test_cache_regression_with_semantic_cache(tmp_path):
    """开启语义缓存（settings 为 frozen dataclass，只能经环境变量）重放前 3 条单轮用例。"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    env = {**os.environ, "SEMANTIC_CACHE_ENABLED": "true"}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.run_eval",
            "--mock",
            "--cache-regression",
            "3",
            "--report",
            str(tmp_path / "report.json"),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = _report(tmp_path)
    regression = report["cache_regression"]
    assert len(regression) == 3
    assert all(r["passed"] for r in regression)
    assert report["summary"]["passed"] == 100
