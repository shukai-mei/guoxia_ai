from guoxia_ai.query.templates import (
    build_building_query,
    build_property_query,
    relaxable,
)


def test_property_query_builds_all_conditions():
    query = build_property_query(
        {"building": "二区一巷二栋", "layout": "两室", "rent_min": 1000, "rent_max": 2000,
         "self_open_only": True, "has_elevator": True}
    )
    assert "p.status = 'AVAILABLE'" in query.sql
    assert "p.rent_status = 'PENDING_RENT'" in query.sql
    assert "b.name LIKE %s" in query.sql
    assert "p.layout LIKE %s" in query.sql
    assert "p.rent >= %s" in query.sql and "p.rent <= %s" in query.sql
    assert "b.self_open_supported = 1" in query.sql
    assert "b.has_elevator = %s" in query.sql
    assert query.sql.rstrip().endswith("LIMIT 20")
    assert query.params == ("%二区一巷二栋%", "两室%", 1000, 2000, 1)


def test_layout_uses_prefix_match():
    query = build_property_query({"layout": "两室"})
    assert "p.layout LIKE %s" in query.sql
    assert query.params == ("两室%",)


def test_relax_budget_drops_rent_max():
    params = {"layout": "两室", "rent_max": 2000}
    relaxed = build_property_query(params, relax_budget=True)
    assert "p.rent <= %s" not in relaxed.sql
    assert "p.rent >= %s" not in relaxed.sql
    assert relaxed.params == ("两室%",)


def test_relaxable_only_when_rent_max_present():
    assert relaxable({"rent_max": 2000}) is True
    assert relaxable({"layout": "两室"}) is False


def test_building_query_joins_housekeeper():
    query = build_building_query({"self_open_only": True})
    assert "FROM t_building b LEFT JOIN t_housekeeper h ON b.housekeeper_id = h.id" in query.sql
    assert "b.self_open_supported = 1" in query.sql
    assert query.params == ()


def test_building_name_uses_like_and_newest_first():
    """楼栋名按包含匹配（用户常省略前缀），列表按 id 倒序（最新接入优先）。"""
    query = build_building_query({"building": "云杉苑"})
    assert "b.name LIKE %s" in query.sql
    assert "ORDER BY b.id DESC" in query.sql
    assert query.params == ("%云杉苑%",)


def test_self_open_escort_filters_negative():
    """管家带看（self_open_only=False）过滤自助开门楼栋，兼容 NULL 存量数据。"""
    query = build_building_query({"self_open_only": False})
    assert "(b.self_open_supported = 0 OR b.self_open_supported IS NULL)" in query.sql
    assert query.params == ()

    prop = build_property_query({"self_open_only": False, "layout": "两室"})
    assert "(b.self_open_supported = 0 OR b.self_open_supported IS NULL)" in prop.sql
    assert prop.params == ("两室%",)


def test_self_open_none_adds_no_filter():
    sql = build_property_query({"layout": "两室"}).sql
    assert "b.self_open_supported = 1" not in sql
    assert "(b.self_open_supported = 0" not in sql
    sql = build_building_query({}).sql
    assert "b.self_open_supported = 1" not in sql
    assert "(b.self_open_supported = 0" not in sql
