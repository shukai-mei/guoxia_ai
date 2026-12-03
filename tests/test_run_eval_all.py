"""统一 runner：--level l3 显式入口与 --level all 三层合并运行（mock）。"""

import asyncio
import json

from evals import run_eval


def _run(tmp_path, argv_extra=()) -> int:
    return asyncio.run(
        run_eval.main(
            ["--mock", "--report", str(tmp_path / "report.json"), *argv_extra]
        )
    )


def _report(tmp_path) -> dict:
    return json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))


def test_explicit_level_l3_equals_legacy_default(tmp_path):
    code = _run(tmp_path, ["--level", "l3"])
    report = _report(tmp_path)
    assert code == 0
    assert report["summary"]["total"] == 100
    assert report["summary"]["passed"] == 100
    assert len(report["results"]) == 100
    # L3 同时挂在 levels.l3 下，与顶层 summary/results 一致
    assert report["levels"]["l3"]["summary"] == report["summary"]
    assert report["levels"]["l3"]["results"] == report["results"]


def test_level_all_runs_three_levels(tmp_path):
    code = _run(tmp_path, ["--level", "all"])
    report = _report(tmp_path)
    assert code == 0
    assert set(report["levels"]) == {"l1", "l2", "l3"}
    # 兼容结构：summary/results 仍是 L3 的 100 条
    assert report["summary"]["total"] == 100
    assert report["summary"]["passed"] == 100
    assert len(report["results"]) == 100
    assert report["levels"]["l1"]["summary"]["total"] == 10
    assert report["levels"]["l1"]["summary"]["passed"] == 10
    assert report["levels"]["l2"]["summary"]["total"] == 8


def test_level_all_mock_repeatable_with_complete_metrics(tmp_path):
    first = _run(tmp_path, ["--level", "all"])
    report_a = _report(tmp_path)
    second = _run(tmp_path, ["--level", "all"])
    report_b = _report(tmp_path)
    assert first == second == 0
    # mock 三层全量确定性：除报告标识/时间戳外两次运行逐字段一致
    for report in (report_a, report_b):
        report.pop("report_id")
        report.pop("created_at")
    assert report_a == report_b
    # 报告分层指标齐全：每层都带 passed/total/pass_rate
    for name in ("l1", "l2", "l3"):
        level = report_a["levels"][name]
        assert set(level) >= {"passed", "total", "pass_rate"}
        assert level["pass_rate"] == level["passed"] / level["total"]


def test_level_l3_below_gate_exits_nonzero(tmp_path, monkeypatch):
    """篡改 golden set 断言后 --level l3 以非零退出码结束（门禁保持）。"""
    from evals import run_eval as runner_mod
    from evals.loader import load_golden_set

    cases = load_golden_set()
    target = next(c for c in cases if c["id"] == "property-001")
    original = target["expect"]
    target["expect"] = {"type": "refuse"}
    monkeypatch.setattr(runner_mod, "load_golden_set", lambda: cases)
    try:
        code = _run(tmp_path, ["--level", "l3", "--min-pass-rate", "1.0"])
    finally:
        target["expect"] = original
    assert code == 1
    report = _report(tmp_path)
    failed = [r for r in report["results"] if not r["passed"]]
    assert [r["id"] for r in failed] == ["property-001"]
