import sqlite3

from guoxia_ai.query.sqllog import QueryLogger, sql_shape

GOOD_SQL_A = (
    "SELECT p.id, p.title FROM t_property p WHERE p.rent <= 2500 LIMIT 20"
)
GOOD_SQL_B = (
    "SELECT p.id, p.title FROM t_property p WHERE p.rent <= 3300 LIMIT 20"
)
BAD_SQL = "SELECT p.id FROM t_property p"


def test_log_writes_all_fields(tmp_path):
    logger = QueryLogger(tmp_path / "log.db")
    logger._insert(
        "s1", "两室多少钱", "property_query", "free_sql", GOOD_SQL_A,
        1, 1, 3, 42,
    )
    with sqlite3.connect(str(tmp_path / "log.db")) as conn:
        row = conn.execute(
            "SELECT session_id, question, intent, path, sql, validation_ok, "
            "execution_ok, result_count, latency_ms, created_at FROM query_log"
        ).fetchone()
    assert row[0] == "s1"
    assert row[1] == "两室多少钱"
    assert row[2] == "property_query"
    assert row[3] == "free_sql"
    assert row[4] == GOOD_SQL_A
    assert (row[5], row[6], row[7], row[8]) == (1, 1, 3, 42)
    assert row[9]


def test_sql_shape_normalizes_literals():
    shape_a = sql_shape(GOOD_SQL_A)
    shape_b = sql_shape(GOOD_SQL_B)
    assert shape_a == shape_b
    assert "?" in shape_a
    assert "2500" not in shape_a


def test_sql_shape_differs_for_different_structures():
    assert sql_shape(GOOD_SQL_A) != sql_shape(BAD_SQL)


async def test_promotion_marks_candidate_above_threshold(tmp_path):
    logger = QueryLogger(tmp_path / "log.db")
    for i in range(10):
        logger._insert(
            "s1", "两室多少钱", "property_query", "free_sql",
            GOOD_SQL_A if i < 9 else GOOD_SQL_B, 1, 1, 1, 0,
        )
    logger._insert("s1", "问题", "property_query", "free_sql", BAD_SQL, 0, 0, 0, 0)
    marked = await logger.maybe_promote(threshold_count=5, threshold_pass_rate=0.9)
    assert len(marked) == 1
    candidates = logger.candidates()
    assert len(candidates) == 1
    assert candidates[0]["total"] == 10
    assert candidates[0]["passed"] == 10


async def test_promotion_not_marked_below_pass_rate(tmp_path):
    logger = QueryLogger(tmp_path / "log.db")
    for _ in range(10):
        logger._insert("s1", "问题", "property_query", "free_sql", GOOD_SQL_A, 0, 0, 0, 0)
    marked = await logger.maybe_promote(threshold_count=5, threshold_pass_rate=0.9)
    assert marked == []
    assert logger.candidates() == []


def test_recent_free_sql_shots_only_returns_successful(tmp_path):
    logger = QueryLogger(tmp_path / "log.db")
    logger._insert("s1", "失败的", "property_query", "free_sql", BAD_SQL, 0, 0, 0, 0)
    logger._insert("s1", "成功的", "property_query", "free_sql", GOOD_SQL_A, 1, 1, 2, 0)
    shots = logger.recent_free_sql_shots()
    assert len(shots) == 1
    assert shots[0]["question"] == "成功的"
    assert shots[0]["sql"] == GOOD_SQL_A
