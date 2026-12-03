"""runner --level l1（mock 模式）：全量通过、可复现、门禁与报告分层指标。"""

import asyncio
import copy
import json

from evals import run_eval
from evals.loader import load_retrieval_set


def _run(tmp_path, argv_extra=()) -> int:
    return asyncio.run(
        run_eval.main(
            ["--mock", "--level", "l1", "--report", str(tmp_path / "report.json"),
             *argv_extra]
        )
    )


def _report(tmp_path) -> dict:
    return json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))


def test_l1_mock_full_run_passes_with_layered_metrics(tmp_path):
    cases = load_retrieval_set()
    code = _run(tmp_path)
    l1 = _report(tmp_path)["levels"]["l1"]
    assert code == 0
    s = l1["summary"]
    assert s["total"] == len(cases)
    assert s["passed"] == len(cases)
    assert s["recall_at_k"] == 1.0
    assert s["mrr"] == 1.0
    assert s["faq_hit_rate"] == 1.0
    assert set(s["by_category"]) == {"faq", "rule", "doc"}
    assert len(l1["results"]) == len(cases)
    assert all(r["passed"] for r in l1["results"])


def test_l1_mock_repeatable(tmp_path):
    assert _run(tmp_path) == 0
    first = _report(tmp_path)
    assert _run(tmp_path, ["--report", str(tmp_path / "report2.json")]) == 0
    second = json.loads((tmp_path / "report2.json").read_text(encoding="utf-8"))
    a, b = first["levels"]["l1"], second["levels"]["l1"]
    assert [r["id"] for r in a["results"]] == [r["id"] for r in b["results"]]
    assert [r["passed"] for r in a["results"]] == [r["passed"] for r in b["results"]]
    assert [r["retrieved"] for r in a["results"]] == [r["retrieved"] for r in b["results"]]


def test_l1_below_gate_exits_nonzero(tmp_path, monkeypatch):
    cases = copy.deepcopy(load_retrieval_set())
    cases[0]["mock_candidates"] = [
        c for c in cases[0]["mock_candidates"] if c["key"] not in cases[0]["expect_sources"]
    ]
    monkeypatch.setattr(run_eval, "load_retrieval_set", lambda: cases)
    code = _run(tmp_path, ["--min-pass-rate", "1.0"])
    assert code == 1
    l1 = _report(tmp_path)["levels"]["l1"]
    failed = [r["id"] for r in l1["results"] if not r["passed"]]
    assert failed == [cases[0]["id"]]
