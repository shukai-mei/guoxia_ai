"""runner --level l2（mock 模式）：双模式报告、执行失败标记、抽样可复现。"""

import asyncio
import json

from evals import run_eval
from evals.loader import load_golden_answers
from evals.semantic import MockGenerator


def _run(tmp_path, argv_extra=()) -> int:
    return asyncio.run(
        run_eval.main(
            ["--mock", "--level", "l2", "--report", str(tmp_path / "report.json"),
             *argv_extra]
        )
    )


def _report(tmp_path, name="report.json") -> dict:
    return json.loads((tmp_path / name).read_text(encoding="utf-8"))


def test_l2_mock_full_run_reports_both_modes(tmp_path):
    cases = load_golden_answers()
    code = _run(tmp_path)
    l2 = _report(tmp_path)["levels"]["l2"]
    assert code == 0
    s = l2["summary"]
    assert s["total"] == len(cases)
    assert s["executed"] == len(cases)
    assert s["execution_failed"] == 0
    # 裸调用注入语料含金标 → mock 裁判判满分
    assert s["by_mode"]["bare"]["executed"] == len(cases)
    assert s["by_mode"]["bare"]["passed"] == len(cases)
    # agent 模式走 mock 管线（房源行/拒答文案），确定性不含金标 → 判 0 分
    assert s["by_mode"]["agent"]["executed"] == len(cases)
    assert s["by_mode"]["agent"]["passed"] == 0
    assert s["passed"] == 0
    assert s["pass_rate"] == 0.0
    for r in l2["results"]:
        assert r["question"], f"{r['id']} 缺少生成问题"
        assert r["modes"]["bare"]["verdicts"][0]["score"] == 10
        assert r["modes"]["bare"]["verdicts"][0]["reason"]
        assert not r["modes"]["bare"]["execution_failed"]


def test_l2_mock_repeatable(tmp_path):
    assert _run(tmp_path) == 0
    first = _report(tmp_path)
    assert _run(tmp_path, ["--report", str(tmp_path / "report2.json")]) == 0
    second = _report(tmp_path, "report2.json")
    a, b = first["levels"]["l2"], second["levels"]["l2"]
    assert [r["id"] for r in a["results"]] == [r["id"] for r in b["results"]]
    assert [r["question"] for r in a["results"]] == [r["question"] for r in b["results"]]
    assert [r["modes"] for r in a["results"]] == [r["modes"] for r in b["results"]]


def test_l2_sample_with_seed_is_repeatable(tmp_path):
    assert _run(tmp_path, ["--sample", "3", "--seed", "42"]) == 0
    first = _report(tmp_path)
    ids = [r["id"] for r in first["levels"]["l2"]["results"]]
    assert len(ids) == 3
    assert first["levels"]["l2"]["summary"]["sample"] == 3
    assert first["levels"]["l2"]["summary"]["seed"] == 42
    assert _run(tmp_path, ["--sample", "3", "--seed", "42",
                           "--report", str(tmp_path / "report2.json")]) == 0
    second = _report(tmp_path, "report2.json")
    assert [r["id"] for r in second["levels"]["l2"]["results"]] == ids


def test_l2_generation_failure_marks_execution_failed(tmp_path, monkeypatch):
    """生成器全挂时：案例标记执行失败，不计入通过率分母，评测仍正常结束。"""

    def _broken(self, answer):
        return None

    monkeypatch.setattr(MockGenerator, "generate", _broken)
    code = _run(tmp_path)
    l2 = _report(tmp_path)["levels"]["l2"]
    assert code == 0
    s = l2["summary"]
    assert s["total"] == len(load_golden_answers())
    assert s["executed"] == 0
    assert s["execution_failed"] == s["total"]
    assert s["pass_rate"] == 0.0
    assert all(r["execution_failed"] for r in l2["results"])
    assert all(r["error"] == "问题生成失败" for r in l2["results"])


def test_l2_judge_failure_marks_case_execution_failed(tmp_path, monkeypatch):
    """裁判不可用时案例标记执行失败（不计入通过率分母）。"""
    from evals.semantic import MockJudge

    def _broken(self, golden, actual):
        return None

    monkeypatch.setattr(MockJudge, "score", _broken)
    code = _run(tmp_path)
    l2 = _report(tmp_path)["levels"]["l2"]
    assert code == 0
    s = l2["summary"]
    assert s["execution_failed"] == s["total"]
    assert s["executed"] == 0
    for r in l2["results"]:
        assert r["error"] == "裁判不可用"
        assert r["modes"]["bare"]["verdicts"][0]["score"] is None
