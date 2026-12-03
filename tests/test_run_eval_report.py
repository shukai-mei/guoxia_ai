"""6.x 报告结构：标识字段、层级顶层指标、归档落盘与 reports 表查询。"""

import asyncio
import json

from evals import run_eval


def _run(tmp_path, argv_extra=()) -> int:
    return asyncio.run(
        run_eval.main(
            ["--mock", "--level", "all", "--report", str(tmp_path / "report.json"),
             *argv_extra]
        )
    )


def _report(tmp_path) -> dict:
    return json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))


def test_report_identity_fields_and_level_metrics(tmp_path):
    assert _run(tmp_path) == 0
    report = _report(tmp_path)
    assert report["report_id"]
    assert report["created_at"]
    assert report["mode"] == "mock"
    for name, level in report["levels"].items():
        assert level["total"] > 0
        assert 0 <= level["passed"] <= level["total"]
        assert 0.0 <= level["pass_rate"] <= 1.0


def test_report_archive_written_beside_main_path(tmp_path):
    assert _run(tmp_path) == 0
    archives = sorted((tmp_path / "reports").glob("report-*.json"))
    assert archives, "未生成 reports/report-<ts>.json 归档"
    archive = json.loads(archives[-1].read_text(encoding="utf-8"))
    assert archive["report_id"] == _report(tmp_path)["report_id"]
    assert set(archive["levels"]) == {"l1", "l2", "l3"}


def test_l3_results_carry_trace_id_field(tmp_path):
    assert _run(tmp_path) == 0
    report = _report(tmp_path)
    assert all("trace_id" in r for r in report["results"])
    assert all(r["trace_id"] is None for r in report["results"])  # mock 无采集


def test_l2_results_carry_scores_reasons_and_trace_id(tmp_path):
    assert _run(tmp_path) == 0
    report = _report(tmp_path)
    for r in report["levels"]["l2"]["results"]:
        assert "trace_id" in r
        assert r["modes"]["bare"]["verdicts"][0]["score"] == 10
        assert r["modes"]["bare"]["verdicts"][0]["reason"]


def test_persist_report_writes_to_store_and_is_queryable(tmp_path):
    from guoxia_ai.trace.store import TraceStore

    store = TraceStore(tmp_path / "traces.db")
    report = {
        "report_id": "r1",
        "created_at": "2026-12-03 10:00:00",
        "mode": "real",
        "levels": {
            "l1": {"passed": 9, "total": 10, "pass_rate": 0.9},
            "l3": {"passed": 100, "total": 100, "pass_rate": 1.0},
        },
    }
    asyncio.run(run_eval._persist_report(report, store))

    listed = asyncio.run(store.list_reports())
    assert len(listed) == 1
    item = listed[0]
    assert item["report_id"] == "r1"
    assert item["mode"] == "real"
    assert item["levels"] == {
        "l1": {"passed": 9, "total": 10, "pass_rate": 0.9},
        "l3": {"passed": 100, "total": 100, "pass_rate": 1.0},
    }
    got = asyncio.run(store.get_report("r1"))
    assert got["report_id"] == "r1"
    assert got["levels"]["l3"]["passed"] == 100
    assert asyncio.run(store.get_report("missing")) is None


def test_last_trace_id_returns_none_without_store():
    app = type("App", (), {"state": type("S", (), {"bundle": type("B", (), {})()})()})()
    assert asyncio.run(run_eval._last_trace_id(app, "s1")) is None


def test_last_trace_id_reads_latest_trace(tmp_path):
    from guoxia_ai.trace.store import TraceStore

    store = TraceStore(tmp_path / "traces.db")
    for i in range(3):
        asyncio.run(
            store.insert(
                {
                    "trace_id": f"t{i}",
                    "session_id": "s1",
                    "turn_index": i + 1,
                    "created_at": f"2026-12-03 10:00:0{i}",
                    "payload": {"nodes": []},
                }
            )
        )
    app = type(
        "App",
        (),
        {"state": type("S", (), {"bundle": type("B", (), {"trace_store": store})()})()},
    )()
    assert asyncio.run(run_eval._last_trace_id(app, "s1")) == "t2"
