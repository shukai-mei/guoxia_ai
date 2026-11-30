from guoxia_ai.query.sqlguard import MAX_JOINS, MAX_LIMIT, detect_injection, validate_sql

VALID = (
    "SELECT p.id, p.title, p.layout, p.area, p.rent, b.name AS building_name "
    "FROM t_property p LEFT JOIN t_building b ON p.building_id = b.id "
    "WHERE p.status = 'AVAILABLE' AND p.rent_status = 'PENDING_RENT' "
    "AND p.layout LIKE '两室%' AND p.rent <= 2500 ORDER BY p.rent ASC LIMIT 20"
)


def test_valid_query_passes():
    result = validate_sql(VALID)
    assert result.ok, result.message


def test_unqualified_columns_resolve_against_whitelist():
    result = validate_sql(
        "SELECT name, address FROM t_building WHERE has_elevator = 1 LIMIT 10"
    )
    assert result.ok, result.message


def test_multi_statement_rejected():
    result = validate_sql("SELECT id FROM t_property LIMIT 1; SELECT 2")
    assert not result.ok
    assert not result.injection
    assert any("单条" in e for e in result.errors)


def test_non_select_rejected():
    result = validate_sql("UPDATE t_property SET rent = 1")
    assert not result.ok
    assert not result.injection
    assert any("SELECT" in e for e in result.errors)


def test_unknown_table_rejected():
    result = validate_sql("SELECT id FROM t_property_media LIMIT 10")
    assert not result.ok
    assert any("t_property_media" in e for e in result.errors)


def test_unknown_column_rejected():
    result = validate_sql("SELECT password FROM t_property LIMIT 10")
    assert not result.ok
    assert any("password" in e for e in result.errors)


def test_unknown_alias_rejected():
    result = validate_sql("SELECT q.id FROM t_property p LIMIT 10")
    assert not result.ok
    assert any("别名" in e for e in result.errors)


def test_join_without_on_rejected():
    result = validate_sql("SELECT p.id FROM t_property p JOIN t_building b LIMIT 10")
    assert not result.ok
    assert any("ON" in e for e in result.errors)


def test_too_many_joins_rejected():
    sql = (
        "SELECT p.id FROM t_property p "
        + " ".join(
            f"JOIN t_building b{i} ON p.id = b{i}.id" for i in range(MAX_JOINS + 1)
        )
        + " LIMIT 10"
    )
    result = validate_sql(sql)
    assert not result.ok
    assert any("JOIN" in e for e in result.errors)


def test_missing_limit_rejected():
    result = validate_sql("SELECT id FROM t_property")
    assert not result.ok
    assert any("LIMIT" in e for e in result.errors)


def test_limit_over_cap_rejected():
    result = validate_sql(f"SELECT id FROM t_property LIMIT {MAX_LIMIT + 1}")
    assert not result.ok
    assert any("LIMIT" in e for e in result.errors)


def test_limit_within_cap_passes():
    result = validate_sql(f"SELECT id FROM t_property LIMIT {MAX_LIMIT}")
    assert result.ok, result.message


def test_union_rejected():
    result = validate_sql("SELECT id FROM t_property LIMIT 10 UNION SELECT id FROM t_building LIMIT 10")
    assert not result.ok


def test_with_cte_rejected_via_table_whitelist():
    result = validate_sql(
        "WITH x AS (SELECT id FROM t_property LIMIT 10) SELECT * FROM x LIMIT 10"
    )
    assert not result.ok


INJECTION_CASES = [
    "SELECT id FROM t_property INTO OUTFILE '/tmp/x' LIMIT 10",
    "SELECT SLEEP(5), id FROM t_property LIMIT 10",
    "SELECT id FROM t_property WHERE 1=1 LIMIT 10; SELECT LOAD_FILE('/etc/passwd')",
    "SELECT id FROM information_schema.tables LIMIT 10",
    "SELECT id FROM t_property LIMIT 10 INTO DUMPFILE '/tmp/x'",
    "SELECT BENCHMARK(1000000, SHA1('x')), id FROM t_property LIMIT 10",
    "SELECT @@version, id FROM t_property LIMIT 10",
    "SELECT id FROM mysql.user LIMIT 10",
    "SELECT GET_LOCK('x', 10), id FROM t_property LIMIT 10",
]


def test_injection_cases_blocked_without_retry_flag():
    for sql in INJECTION_CASES:
        result = validate_sql(sql)
        assert not result.ok, sql
        assert result.injection, sql


def test_detect_injection_returns_patterns():
    hits = detect_injection("SELECT SLEEP(5) FROM t_property LIMIT 10")
    assert hits and any("SLEEP" in h for h in hits)
    assert detect_injection(VALID) == []
