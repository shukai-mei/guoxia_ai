"""评测 fixture：golden set 依赖的楼栋与房源数据（评测楼栋· 前缀，自建自清）。

真实模式写入共享测试库前按唯一前缀自建，跑完清理；mock 模式直接引用同源数据。
"""

import aiomysql

BUILDING_PREFIX = "评测楼栋·"

BUILDINGS = [
    {"name": "评测楼栋·云杉苑", "address": "评测路1号", "has_elevator": 1, "self_open_supported": 1},
    {"name": "评测楼栋·青藤苑", "address": "评测路2号", "has_elevator": 1, "self_open_supported": 0},
    {"name": "评测楼栋·桂香苑", "address": "评测路3号", "has_elevator": 0, "self_open_supported": 1},
    {"name": "评测楼栋·竹影苑", "address": "评测路4号", "has_elevator": 0, "self_open_supported": 0},
]

PROPERTIES = [
    {"title": "评测房源·云杉两室A", "building": "评测楼栋·云杉苑", "layout": "两室一厅", "area": 55, "rent": 2400},
    {"title": "评测房源·云杉两室B", "building": "评测楼栋·云杉苑", "layout": "两室一厅", "area": 68, "rent": 3200},
    {"title": "评测房源·云杉一室", "building": "评测楼栋·云杉苑", "layout": "一室一厅", "area": 38, "rent": 1600},
    {"title": "评测房源·云杉三室", "building": "评测楼栋·云杉苑", "layout": "三室两厅", "area": 92, "rent": 4800},
    {"title": "评测房源·青藤两室A", "building": "评测楼栋·青藤苑", "layout": "两室一厅", "area": 50, "rent": 2100},
    {"title": "评测房源·青藤两室B", "building": "评测楼栋·青藤苑", "layout": "两室一厅", "area": 75, "rent": 3500},
    {"title": "评测房源·青藤四室", "building": "评测楼栋·青藤苑", "layout": "四室两厅", "area": 110, "rent": 5600},
    {"title": "评测房源·桂香一室", "building": "评测楼栋·桂香苑", "layout": "一室一厅", "area": 35, "rent": 1500},
    {"title": "评测房源·桂香两室", "building": "评测楼栋·桂香苑", "layout": "两室一厅", "area": 58, "rent": 2600},
    {"title": "评测房源·竹影三室", "building": "评测楼栋·竹影苑", "layout": "三室两厅", "area": 88, "rent": 3900},
    {"title": "评测房源·竹影两室", "building": "评测楼栋·竹影苑", "layout": "两室一厅", "area": 60, "rent": 2900},
    {"title": "评测房源·竹影一室", "building": "评测楼栋·竹影苑", "layout": "一室一厅", "area": 32, "rent": 1400},
]

BUILDING_COLS = (
    "name, address, has_elevator, self_open_supported, slot_start_time, slot_end_time, "
    "slot_duration_minutes, created_at, updated_at"
)
PROPERTY_COLS = (
    "title, location, layout, area, rent, contact, building_id, status, rent_status, "
    "created_at, updated_at"
)


def _parse_dsn(dsn: str) -> dict:
    # mysql://user:pass@host:port/db
    rest = dsn[len("mysql://") :]
    auth, hostpart = rest.rsplit("@", 1)
    user, password = auth.split(":", 1)
    host_port, db = hostpart.rsplit("/", 1)
    host, _, port = host_port.partition(":")
    return {
        "host": host,
        "port": int(port or 3306),
        "user": user,
        "password": password,
        "db": db,
    }


async def seed(dsn: str) -> None:
    """幂等写入评测 fixture（按唯一前缀重入时先清后插）。"""
    cfg = _parse_dsn(dsn)
    conn = await aiomysql.connect(**cfg, autocommit=True)
    try:
        cur = await conn.cursor()
        await cur.execute(
            "DELETE FROM t_property WHERE title LIKE '评测房源·%'"
        )
        await cur.execute(
            "DELETE FROM t_building WHERE name LIKE '评测楼栋·%'"
        )
        building_ids: dict[str, int] = {}
        for b in BUILDINGS:
            await cur.execute(
                f"INSERT INTO t_building ({BUILDING_COLS}) VALUES "
                "(%s,%s,%s,%s,'09:00:00','21:00:00',60,NOW(),NOW())",
                (b["name"], b["address"], b["has_elevator"], b["self_open_supported"]),
            )
            building_ids[b["name"]] = cur.lastrowid
        for p in PROPERTIES:
            await cur.execute(
                f"INSERT INTO t_property ({PROPERTY_COLS}) VALUES "
                "(%s,%s,%s,%s,%s,'评测客服',%s,'AVAILABLE','PENDING_RENT',NOW(),NOW())",
                (
                    p["title"],
                    f"{p['building']} 101",
                    p["layout"],
                    p["area"],
                    p["rent"],
                    building_ids[p["building"]],
                ),
            )
        await cur.close()
    finally:
        conn.close()


async def cleanup(dsn: str) -> None:
    cfg = _parse_dsn(dsn)
    conn = await aiomysql.connect(**cfg, autocommit=True)
    try:
        cur = await conn.cursor()
        await cur.execute("DELETE FROM t_property WHERE title LIKE '评测房源·%'")
        await cur.execute("DELETE FROM t_building WHERE name LIKE '评测楼栋·%'")
        await cur.close()
    finally:
        conn.close()


def building_rows() -> list[dict]:
    return [
        {
            "id": i,
            "name": b["name"],
            "address": b["address"],
            "has_elevator": b["has_elevator"],
            "total_floors": 7,
            "elevator_ratio": "2梯4户",
            "self_open_supported": b["self_open_supported"],
            "housekeeper_name": "评测管家",
        }
        for i, b in enumerate(BUILDINGS, start=1)
    ]


def property_rows() -> list[dict]:
    return [
        {
            "id": i,
            "title": p["title"],
            "layout": p["layout"],
            "area": p["area"],
            "rent": p["rent"],
            "description": "评测fixture房源",
            "building_name": p["building"],
            "self_open_supported": next(
                b["self_open_supported"] for b in BUILDINGS if b["name"] == p["building"]
            ),
            "has_elevator": next(
                b["has_elevator"] for b in BUILDINGS if b["name"] == p["building"]
            ),
        }
        for i, p in enumerate(PROPERTIES, start=1)
    ]
