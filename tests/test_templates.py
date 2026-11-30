from guoxia_ai.query.templates import (
    build_building_query,
    build_property_query,
    relaxable,
)


def test_property_query_builds_all_conditions():
    query = build_property_query(
        {"building": "二区一巷二栋", "layout": "2室", "rent_min": 1000, "rent_max": 2000,
         "self_open_only": True, "has_elevator": True}
    )
    assert "p.status = 'AVAILABLE'" in query.sql
    assert "p.rent_status = 'PENDING_RENT'" in query.sql
    assert "b.name = %s" in query.sql
    assert "p.layout LIKE %s" in query.sql
    assert "p.rent >= %s" in query.sql and "p.rent <= %s" in query.sql
    assert "b.self_open_supported = 1" in query.sql
    assert "b.has_elevator = %s" in query.sql
    assert query.sql.rstrip().endswith("LIMIT 20")
    assert query.params == ("二区一巷二栋", "2室%", 1000, 2000, 1)


def test_layout_uses_prefix_match():
    query = build_property_query({"layout": "2室"})
    assert "p.layout LIKE %s" in query.sql
    assert query.params == ("2室%",)


def test_relax_budget_drops_rent_max():
    params = {"layout": "2室", "rent_max": 2000}
    relaxed = build_property_query(params, relax_budget=True)
    assert "p.rent <= %s" not in relaxed.sql
    assert "p.rent >= %s" not in relaxed.sql
    assert relaxed.params == ("2室%",)


def test_relaxable_only_when_rent_max_present():
    assert relaxable({"rent_max": 2000}) is True
    assert relaxable({"layout": "2室"}) is False


def test_building_query_joins_housekeeper():
    query = build_building_query({"self_open_only": True})
    assert "FROM t_building b LEFT JOIN t_housekeeper h ON b.housekeeper_id = h.id" in query.sql
    assert "b.self_open_supported = 1" in query.sql
    assert query.params == ()
