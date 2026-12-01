"""参数化查询模板：LLM 只填参数不写 SQL 文本，误差面缩小到参数与模板选择。

空结果放宽：预算上限（rent_max）为非核心条件，可去除后重查一次。
"""

from dataclasses import dataclass

STATUS_FILTER = "p.status = 'AVAILABLE' AND p.rent_status = 'PENDING_RENT'"
RESULT_LIMIT = 20


@dataclass(frozen=True)
class SqlQuery:
    sql: str
    params: tuple


def build_property_query(params: dict, relax_budget: bool = False) -> SqlQuery:
    where = [STATUS_FILTER]
    values: list = []
    if params.get("building"):
        where.append("b.name LIKE %s")
        values.append(f"%{params['building']}%")
    if params.get("layout"):
        where.append("p.layout LIKE %s")
        values.append(f"{params['layout']}%")
    if params.get("rent_min") is not None:
        where.append("p.rent >= %s")
        values.append(params["rent_min"])
    if params.get("rent_max") is not None and not relax_budget:
        where.append("p.rent <= %s")
        values.append(params["rent_max"])
    if params.get("self_open_only") is True:
        where.append("b.self_open_supported = 1")
    elif params.get("self_open_only") is False:
        where.append("(b.self_open_supported = 0 OR b.self_open_supported IS NULL)")
    if params.get("has_elevator") is not None:
        where.append("b.has_elevator = %s")
        values.append(1 if params["has_elevator"] else 0)
    sql = (
        "SELECT p.id, p.title, p.layout, p.area, p.rent, p.description, "
        "b.name AS building_name, b.self_open_supported "
        "FROM t_property p LEFT JOIN t_building b ON p.building_id = b.id "
        f"WHERE {' AND '.join(where)} ORDER BY p.rent ASC LIMIT {RESULT_LIMIT}"
    )
    return SqlQuery(sql, tuple(values))


def relaxable(params: dict) -> bool:
    return params.get("rent_max") is not None


def build_building_query(params: dict) -> SqlQuery:
    where = ["1=1"]
    values: list = []
    if params.get("building"):
        where.append("b.name LIKE %s")
        values.append(f"%{params['building']}%")
    if params.get("self_open_only") is True:
        where.append("b.self_open_supported = 1")
    elif params.get("self_open_only") is False:
        where.append("(b.self_open_supported = 0 OR b.self_open_supported IS NULL)")
    if params.get("has_elevator") is not None:
        where.append("b.has_elevator = %s")
        values.append(1 if params["has_elevator"] else 0)
    sql = (
        "SELECT b.id, b.name, b.address, b.has_elevator, b.total_floors, "
        "b.elevator_ratio, b.self_open_supported, h.name AS housekeeper_name "
        "FROM t_building b LEFT JOIN t_housekeeper h ON b.housekeeper_id = h.id "
        f"WHERE {' AND '.join(where)} ORDER BY b.id DESC LIMIT {RESULT_LIMIT}"
    )
    return SqlQuery(sql, tuple(values))
