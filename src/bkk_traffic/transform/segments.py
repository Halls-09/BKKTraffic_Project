"""Silver: segment dimension + road-network graph (static, built once from all days).

Segment = directed road stretch (from_loc, to_loc, from_dir) between two TMC points.

itic_segments.parquet, one row per segment:
  * names: most frequent road / from / to name in the events
  * coordinates of both ends: Bangkok table first, full TMC table as fallback
  * length_m: great-circle distance between the two ends (NULL for self-loops, where
    from_loc = to_loc: the stretch lies inside one TMC location, ~1% of rows)
  * road attributes from the TMC table: road class (L1.1 motorway ... L1.4 3rd class),
    road number, and the type of the end points (cross-roads, T-junction, toll plaza, ...)
  * nearest Open-Meteo point (by segment midpoint, district centroid as fallback)
  * completeness / is_target copied from itic_segment_stats

itic_segment_graph.parquet, one row per (segment, neighbour, relation):
  * down1: segments that start where this one ends (traffic flows into them)
  * up1:   segments that end where this one starts (traffic flows from them)
  * down2: two hops downstream
  U-turns back onto the same pair of points and self-loops are excluded as neighbours.

Run:  uv run python -m bkk_traffic.transform.segments
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

from bkk_traffic.config import path
from bkk_traffic.ingest.common import connect, plain, rel, write_json

SEGMENT = ("from_loc", "to_loc", "from_dir")
KEY = ", ".join(SEGMENT)


def _ref(name: str) -> str:
    f = path("bronze") / "reference" / name / "part.parquet"
    if not f.exists():
        raise FileNotFoundError(f"ไม่พบ {rel(f)} (รัน ingest.reference ก่อน)")
    return f"read_parquet('{f.as_posix()}')"


def _haversine(lat1: str, lon1: str, lat2: str, lon2: str) -> str:
    return (
        f"2 * 6371000 * asin(sqrt(pow(sin(radians({lat2} - {lat1}) / 2), 2) + "
        f"cos(radians({lat1})) * cos(radians({lat2})) * pow(sin(radians({lon2} - {lon1}) / 2), 2)))"
    )


def build() -> dict:
    stats_file = path("silver") / "itic_segment_stats.parquet"
    if not stats_file.exists():
        raise FileNotFoundError(
            f"ไม่พบ {rel(stats_file)} (รัน transform.itic_15min --stats ก่อน)"
        )
    events = (path("silver") / "itic_events").as_posix() + "/date=*/part.parquet"

    con = connect()
    # most frequent names per segment (small groups, so the hash table stays small)
    con.execute(f"""
        CREATE TEMP TABLE names AS
        SELECT {KEY},
               arg_max(road_name, n) FILTER (WHERE road_name IS NOT NULL) AS road_name,
               arg_max(from_name, n) FILTER (WHERE from_name IS NOT NULL) AS from_name,
               arg_max(to_name, n)   FILTER (WHERE to_name IS NOT NULL)   AS to_name
        FROM (
            SELECT {KEY}, road_name, from_name, to_name, count(*) AS n
            FROM read_parquet('{events}') GROUP BY ALL
        ) GROUP BY ALL
    """)
    con.execute(f"""
        CREATE TEMP TABLE pts AS
        SELECT e.loc_code,
               coalesce(b.lat, e.lat) AS lat, coalesce(b.lon, e.lon) AS lon,
               CASE WHEN b.lat IS NOT NULL THEN 'tmc_bkk' WHEN e.lat IS NOT NULL THEN 'tmc_en' END AS coords_source,
               e.subtype, e.linear_ref
        FROM {_ref("tmc_en")} e LEFT JOIN {_ref("tmc_bkk")} b USING (loc_code)
        UNION ALL   -- Bangkok-table points that are missing from the full table
        SELECT b.loc_code, b.lat, b.lon, 'tmc_bkk', NULL, NULL
        FROM {_ref("tmc_bkk")} b ANTI JOIN {_ref("tmc_en")} e USING (loc_code)
    """)
    con.execute(f"""
        CREATE TEMP TABLE subtype_desc AS
        SELECT class || tcd || '.' || stcd AS subtype, sdesc FROM {_ref("tmc_subtypes")}
    """)
    con.execute(f"""
        CREATE TEMP TABLE wpt AS
        SELECT DISTINCT point, latitude AS lat, longitude AS lon FROM {_ref("weather")}
    """)
    con.execute(f"""
        CREATE TEMP TABLE seg AS
        WITH s AS (SELECT * FROM read_parquet('{stats_file.as_posix()}')),
        j AS (
            SELECT s.*, n.road_name, n.from_name, n.to_name,
                   pf.lat AS from_lat, pf.lon AS from_lon, pt.lat AS to_lat, pt.lon AS to_lon,
                   coalesce(pf.coords_source, pt.coords_source) AS coords_source,
                   pf.subtype AS from_subtype, pt.subtype AS to_subtype,
                   coalesce(pf.linear_ref, pt.linear_ref) AS road_lcd,
                   s.from_loc = s.to_loc AS is_self_loop
            FROM s
            LEFT JOIN names n USING ({KEY})
            LEFT JOIN pts pf ON pf.loc_code = s.from_loc
            LEFT JOIN pts pt ON pt.loc_code = s.to_loc
        )
        SELECT j.*,
               (from_lat + coalesce(to_lat, from_lat)) / 2 AS mid_lat,
               (from_lon + coalesce(to_lon, from_lon)) / 2 AS mid_lon,
               CASE WHEN NOT is_self_loop THEN {_haversine("from_lat", "from_lon", "to_lat", "to_lon")} END AS length_m,
               r.subtype      AS road_subtype,
               rd.sdesc       AS road_class,
               r.road_number  AS road_number,
               fd.sdesc       AS from_point_type,
               td.sdesc       AS to_point_type
        FROM j
        LEFT JOIN {_ref("tmc_en")} r ON r.loc_code = j.road_lcd
        LEFT JOIN subtype_desc rd ON rd.subtype = r.subtype
        LEFT JOIN subtype_desc fd ON fd.subtype = j.from_subtype
        LEFT JOIN subtype_desc td ON td.subtype = j.to_subtype
    """)
    # nearest weather point: segment midpoint, else district centroid
    con.execute(f"""
        CREATE TEMP TABLE seg_point AS
        WITH loc AS (
            SELECT s.{SEGMENT[0]}, s.{SEGMENT[1]}, s.{SEGMENT[2]},
                   coalesce(s.mid_lat, d.centroid_lat) AS lat, coalesce(s.mid_lon, d.centroid_lon) AS lon,
                   s.mid_lat IS NULL AS point_from_district
            FROM seg s LEFT JOIN {_ref("districts")} d USING (adm2_pcode)
        )
        SELECT {KEY}, arg_min(w.point, pow(loc.lat - w.lat, 2) + pow(loc.lon - w.lon, 2)) AS weather_point,
               any_value(point_from_district) AS weather_point_from_district
        FROM loc, wpt w GROUP BY ALL
    """)

    out = path("silver") / "itic_segments.parquet"
    tmp = out.with_suffix(".tmp")
    con.execute(f"""
        COPY (
            SELECT s.from_loc, s.to_loc, s.from_dir, s.adm2_pcode, s.n_district_labels,
                   s.road_name, s.from_name, s.to_name, s.road_lcd, s.road_number,
                   s.road_subtype, s.road_class, s.from_subtype, s.from_point_type,
                   s.to_subtype, s.to_point_type,
                   s.from_lat, s.from_lon, s.to_lat, s.to_lon, s.mid_lat, s.mid_lon, s.coords_source,
                   s.length_m::REAL AS length_m, s.is_self_loop,
                   p.weather_point, p.weather_point_from_district,
                   s.median_sublinks, s.n_buckets_all, s.n_train_buckets, s.n_train_eval_buckets,
                   s.completeness_train_eval, s.is_target, s.first_ts, s.last_ts
            FROM seg s LEFT JOIN seg_point p USING ({KEY})
            ORDER BY {KEY}
        ) TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    os.replace(tmp, out)

    graph = path("silver") / "itic_segment_graph.parquet"
    gtmp = graph.with_suffix(".tmp")
    con.execute(f"""
        COPY (
            WITH s AS (SELECT {KEY} FROM seg WHERE NOT is_self_loop),
            down1 AS (
                SELECT a.from_loc, a.to_loc, a.from_dir,
                       b.from_loc AS nb_from_loc, b.to_loc AS nb_to_loc, b.from_dir AS nb_from_dir
                FROM s a JOIN s b ON b.from_loc = a.to_loc AND b.to_loc <> a.from_loc
            ),
            up1 AS (
                SELECT a.from_loc, a.to_loc, a.from_dir,
                       b.from_loc AS nb_from_loc, b.to_loc AS nb_to_loc, b.from_dir AS nb_from_dir
                FROM s a JOIN s b ON b.to_loc = a.from_loc AND b.from_loc <> a.to_loc
            ),
            down2 AS (
                SELECT DISTINCT d1.from_loc, d1.to_loc, d1.from_dir,
                       d2.nb_from_loc, d2.nb_to_loc, d2.nb_from_dir
                FROM down1 d1
                JOIN down1 d2 ON d2.from_loc = d1.nb_from_loc AND d2.to_loc = d1.nb_to_loc
                             AND d2.from_dir = d1.nb_from_dir
                WHERE d2.nb_to_loc <> d1.from_loc AND d2.nb_from_loc <> d1.from_loc
            )
            SELECT *, 'down1' AS relation FROM down1
            UNION ALL SELECT *, 'up1' FROM up1
            UNION ALL SELECT *, 'down2' FROM down2
            ORDER BY relation, {KEY}
        ) TO '{gtmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    os.replace(gtmp, graph)

    summary = con.execute(f"""
        WITH g AS (SELECT * FROM read_parquet('{graph.as_posix()}')),
        t AS (SELECT {KEY} FROM seg WHERE is_target)
        SELECT
            (SELECT count(*) FROM seg),
            (SELECT count(*) FROM seg WHERE is_target),
            (SELECT count(*) FROM seg WHERE from_lat IS NULL OR to_lat IS NULL),
            (SELECT count(*) FROM seg WHERE is_self_loop),
            (SELECT count(*) FROM seg WHERE road_subtype IS NULL),
            (SELECT median(length_m) FROM seg),
            (SELECT count(*) FROM t SEMI JOIN (SELECT * FROM g WHERE relation = 'down1') g USING ({KEY})),
            (SELECT count(*) FROM t SEMI JOIN (SELECT * FROM g WHERE relation = 'up1') g USING ({KEY})),
            (SELECT count(*) FILTER (WHERE relation = 'down1') FROM g),
            (SELECT count(*) FILTER (WHERE relation = 'up1') FROM g),
            (SELECT count(*) FILTER (WHERE relation = 'down2') FROM g)
    """).fetchone()
    by_point = dict(
        con.execute(
            "SELECT weather_point, count(*) FROM seg_point GROUP BY 1 ORDER BY 1"
        ).fetchall()
    )
    by_class = dict(
        con.execute(
            "SELECT coalesce(road_class, '(unknown)'), count(*) FROM seg GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
    )
    con.close()
    (
        n_seg,
        n_target,
        n_no_coords,
        n_loop,
        n_no_class,
        med_len,
        t_down,
        t_up,
        e_d1,
        e_u1,
        e_d2,
    ) = (plain(v) for v in summary)
    report = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_segments": n_seg,
        "n_target_segments": n_target,
        "n_missing_coords": n_no_coords,
        "n_self_loops": n_loop,
        "n_unknown_road_class": n_no_class,
        "median_length_m": round(med_len, 1) if med_len else None,
        "segments_by_road_class": by_class,
        "segments_by_weather_point": by_point,
        "graph_edges": {"down1": e_d1, "up1": e_u1, "down2": e_d2},
        "targets_with_downstream": t_down,
        "targets_with_upstream": t_up,
        "files": [rel(out), rel(graph)],
    }
    write_json(path("silver") / "_quality" / "itic_segments.json", report)
    return report


if __name__ == "__main__":
    r = build()
    print(
        f"segments={r['n_segments']:,} (target {r['n_target_segments']:,})  "
        f"ไม่มีพิกัด={r['n_missing_coords']}  self-loop={r['n_self_loops']}  "
        f"ไม่รู้ระดับถนน={r['n_unknown_road_class']}  ความยาว median={r['median_length_m']} ม.\n"
        f"graph: {r['graph_edges']}  target ที่มี downstream {r['targets_with_downstream']:,} / "
        f"upstream {r['targets_with_upstream']:,}\n"
        f"road class: {r['segments_by_road_class']}\nweather point: {r['segments_by_weather_point']}"
    )
