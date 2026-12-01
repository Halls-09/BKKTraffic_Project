"""Gold: the training table. One row per target segment x forecast issue time.

Time convention (unit = 15-minute bucket, see transform/itic_15min.py)
    ts           start of the latest COMPLETE bucket at issue time; that bucket is [ts, ts+15)
    issue_time   t = ts + 15 min: the moment the forecast is made (bucket ts just became known)
    target_ts    ts + horizon (60 min = 4 buckets) -> target bucket [t+45, t+60), known at t+60
                 D1 (decided 2026-11-21): the target is this single bucket, as in the proposal

Leakage rules (proposal 6.2), enforced by construction and tested in tests/test_gold.py:
  * every observed feature comes from buckets with ts' <= ts (available_time <= issue_time)
  * weather uses only hours whose end-of-hour stamp is <= issue_time (no future rain)
  * calendar / time-of-day features describe the TARGET time: allowed, they are known in advance
  * free-flow speed and historical averages are computed from the train window only;
    for train rows the historical average leaves the row's own target day out
  * Traffy district features are the team's train-only table
  * split is by target time; rows whose issue time and target time fall in different splits
    are dropped (purge), so no row straddles a split boundary

Steps
    build_artifacts()  train-only: free-flow (P90) per segment, ratio history per slot
    build_day(day)     features + labels for every target segment, issue times in that day
    build_summary()    row counts per split, label balance, null shares, feature groups

Output
    data/gold/_artifacts/{freeflow,hist_slot,hist_hour}.parquet + artifacts.json
    data/gold/itic_features/date=YYYY-MM-DD/part.parquet       (date = issue date)
    data/gold/_quality/date=YYYY-MM-DD.json, summary.json, feature_groups.json

Run without Airflow:
    uv run python -m bkk_traffic.features.gold --artifacts
    uv run python -m bkk_traffic.features.gold 2022-06-01 2022-09-30   # days, then summary
    uv run python -m bkk_traffic.features.gold --summary
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from bkk_traffic.config import load_config, path
from bkk_traffic.ingest.common import connect, plain, rel, write_json

SEGMENT = ("from_loc", "to_loc", "from_dir")
KEY = ", ".join(SEGMENT)
BUCKET = 15  # minutes
SLOTS_PER_DAY = 24 * 60 // BUCKET

# which columns are model inputs, grouped as in proposal 8 (used for ablation, B3)
FEATURE_GROUPS: dict[str, list[str]] = {
    "current": [
        *[f"ratio_lag{k}" for k in range(8)],
        "speed_lag0",
        "level_lag0",
        "n_snaps_lag0",
        "covered_min_lag0",
        "n_sublinks_lag0",
        "flag_jump_lag0",
        "ratio_mean_1h",
        "ratio_mean_2h",
        "ratio_min_1h",
        "ratio_max_1h",
        "ratio_delta_15m",
        "ratio_delta_45m",
        "n_obs_1h",
        "n_obs_2h",
        "last_ratio",
        "minutes_since_obs",
    ],
    "history": [
        "hist_ratio",
        "hist_ratio_std",
        "hist_n",
        "hist_level",
        "ratio_target_1d",
        "ratio_target_7d",
    ],
    "time": [
        "target_hour",
        "target_slot",
        "target_slot_sin",
        "target_slot_cos",
        "target_dow",
        "issue_hour",
    ],
    "calendar": [
        "is_working_day",
        "is_weekend",
        "is_friday",
        "is_holiday",
        "is_bank_holiday",
        "is_payday",
        "is_gov_payday",
        "is_payday_25",
        "is_month_end_workday",
        "is_school_term",
        "is_day_before_off",
    ],
    "rain": ["rain_1h", "rain_3h", "rain_6h", "temp_c"],
    "neighbours": [
        "down1_ratio_lag0",
        "down1_ratio_mean_1h",
        "down1_n",
        "up1_ratio_lag0",
        "up1_ratio_mean_1h",
        "up1_n",
        "down2_ratio_lag0",
        "down2_n",
        "road_ratio_lag0",
        "district_ratio_lag0",
    ],
    "road": [
        "ff_speed",
        "length_m",
        "is_self_loop",
        "road_class",
        "from_point_type",
        "to_point_type",
        "median_sublinks",
        "completeness_train_eval",
        "district_area_sqkm",
    ],
    "traffy": [
        "traffy_flood_per_day",
        "traffy_traffic_per_day",
        "traffy_flood_per_sq_km",
        "traffy_traffic_per_sq_km",
    ],
}
LABELS = ["y_ratio", "y_congested", "is_onset"]
META = [
    *SEGMENT,
    "adm2_pcode",
    "weather_point",
    "ts",
    "issue_time",
    "target_ts",
    "split",
    "y_speed",
    "y_n_snaps",
    "y_flag_jump",
    "y_ratio_gt_max",
    "day_type",
]


class GoldError(RuntimeError):
    """A gold-table invariant failed: do not publish."""


# ---------------------------------------------------------------- helpers
def _day(day: date | str) -> date:
    return day if isinstance(day, date) else date.fromisoformat(day)


def _cfg() -> dict:
    return load_config()


def _seg15_files(days: list[date]) -> list[str]:
    root = path("silver") / "itic_seg15"
    return [
        (root / f"date={d.isoformat()}" / "part.parquet").as_posix()
        for d in days
        if (root / f"date={d.isoformat()}" / "part.parquet").exists()
    ]


def _ref(name: str) -> str:
    f = path("bronze") / "reference" / name / "part.parquet"
    if not f.exists():
        raise FileNotFoundError(f"ไม่พบ {rel(f)}")
    return f"read_parquet('{f.as_posix()}')"


def _silver(name: str) -> str:
    f = path("silver") / name
    if not f.exists():
        raise FileNotFoundError(f"ไม่พบ {rel(f)}")
    return f"read_parquet('{f.as_posix()}')"


def _art(name: str) -> Path:
    return path("gold") / "_artifacts" / f"{name}.parquet"


def _split_case(col: str) -> str:
    s = _cfg()["split"]
    return (
        f"CASE WHEN {col} BETWEEN DATE '{s['train'][0]}' AND DATE '{s['train'][1]}' THEN 'train' "
        f"WHEN {col} BETWEEN DATE '{s['val'][0]}' AND DATE '{s['val'][1]}' THEN 'val' "
        f"WHEN {col} BETWEEN DATE '{s['test'][0]}' AND DATE '{s['test'][1]}' THEN 'test' END"
    )


def _copy(con, sql: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    con.execute(
        f"COPY ({sql}) TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)"
    )
    os.replace(tmp, out)


# ---------------------------------------------------------------- step 1: train-only artifacts
def build_artifacts() -> dict:
    cfg = _cfg()
    tr0, tr1 = (date.fromisoformat(x) for x in cfg["split"]["train"])
    q = float(cfg["target"]["freeflow_quantile"])
    min_n = int(cfg["transform"]["itic"]["min_train_buckets"])
    days = [tr0 + timedelta(days=i) for i in range((tr1 - tr0).days + 1)]
    files = _seg15_files(days)
    if len(files) != len(days):
        raise FileNotFoundError(
            f"silver/itic_seg15 ช่วง train ไม่ครบ ({len(files)}/{len(days)} วัน)"
        )

    con = connect()
    con.execute(f"""
        CREATE TEMP TABLE tr AS
        SELECT s.{SEGMENT[0]}, s.{SEGMENT[1]}, s.{SEGMENT[2]}, s.ts, s.speed, s.level_mean,
               c.is_working_day
        FROM read_parquet({files}) s
        JOIN {_ref("calendar_team")} c ON c.date = s.ts::DATE
        WHERE s.ts >= TIMESTAMP '{tr0}' AND s.ts < TIMESTAMP '{tr1 + timedelta(days=1)}'
    """)
    _copy(
        con,
        f"""
        SELECT {KEY}, quantile_cont(speed, {q})::REAL AS ff_speed, count(*) AS n_train_buckets
        FROM tr GROUP BY ALL HAVING count(*) >= {min_n}
        ORDER BY {KEY}
        """,
        _art("freeflow"),
    )
    con.execute(
        f"CREATE TEMP TABLE ff AS SELECT * FROM read_parquet('{_art('freeflow').as_posix()}')"
    )
    # sums, not means, so build_day can leave a train row's own target day out
    hist_sql = """
        SELECT {KEY}, {slot} AS {name}, is_working_day,
               count(*) AS n, sum(r) AS s, sum(r * r) AS ss, avg(level_mean) AS level
        FROM (SELECT tr.*, tr.speed / ff.ff_speed AS r FROM tr JOIN ff USING ({KEY}))
        GROUP BY ALL
        ORDER BY ALL
    """
    _copy(
        con,
        hist_sql.format(
            KEY=KEY, slot=f"(hour(ts) * 60 + minute(ts)) // {BUCKET}", name="slot"
        ),
        _art("hist_slot"),
    )
    _copy(
        con, hist_sql.format(KEY=KEY, slot="hour(ts)", name="hour"), _art("hist_hour")
    )
    n_ff = con.execute("SELECT count(*) FROM ff").fetchone()[0]
    con.close()
    meta = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "computed_from_split": "train",
        "train": [tr0.isoformat(), tr1.isoformat()],
        "freeflow_quantile": q,
        "min_train_buckets": min_n,
        "n_segments_with_freeflow": plain(n_ff),
        "files": [rel(_art(n)) for n in ("freeflow", "hist_slot", "hist_hour")],
    }
    write_json(path("gold") / "_artifacts" / "artifacts.json", meta)
    return meta


# ---------------------------------------------------------------- step 2: one day
def build_day(day: date | str) -> dict:
    d = _day(day)
    cfg = _cfg()
    g = cfg["gold"]
    thr = float(cfg["target"]["congestion_threshold"])
    horizon = int(cfg["target"]["horizon_minutes"])
    if horizon % BUCKET:
        raise ValueError("horizon_minutes ต้องหารด้วย 15 ลงตัว")
    n_lags = int(g["n_lags"])
    max_age = int(g["last_obs_max_hours"]) * 60
    hist_min_n = int(g["hist_min_n"])
    ratio_max = float(g["ratio_plausible_max"])
    for name in ("freeflow", "hist_slot", "hist_hour"):
        if not _art(name).exists():
            raise FileNotFoundError(f"ไม่พบ {rel(_art(name))} (รัน --artifacts ก่อน)")
    today = _seg15_files([d])
    if not today:
        raise FileNotFoundError(f"ไม่พบ silver/itic_seg15 ของ {d}")
    # 7 days back (for "same slot last week") + 1 day ahead (targets after 23:00)
    window = [d + timedelta(days=i) for i in range(-8, 2)]
    files = _seg15_files(window)
    t0, t1 = (
        datetime.combine(d, datetime.min.time()),
        datetime.combine(d + timedelta(days=1), datetime.min.time()),
    )

    con = connect()
    con.execute(
        f"CREATE TEMP TABLE ff AS SELECT * FROM read_parquet('{_art('freeflow').as_posix()}')"
    )
    con.execute(f"""
        CREATE TEMP TABLE obs AS
        SELECT s.{SEGMENT[0]}, s.{SEGMENT[1]}, s.{SEGMENT[2]}, s.ts, s.speed, s.level_mean,
               s.n_snaps, s.covered_min, s.n_sublinks, s.flag_jump,
               (s.speed / ff.ff_speed)::REAL AS ratio
        FROM read_parquet({files}) s JOIN ff USING ({KEY})
    """)
    con.execute(f"""
        CREATE TEMP TABLE seg AS
        SELECT s.*, ff.ff_speed, d.area_sqkm AS district_area_sqkm,
               t.train_flood_per_day, t.train_traffic_per_day,
               t.train_flood_per_sq_km, t.train_traffic_per_sq_km
        FROM {_silver("itic_segments.parquet")} s
        JOIN ff USING ({KEY})
        LEFT JOIN {_ref("districts")} d USING (adm2_pcode)
        LEFT JOIN {_ref("traffy_district_static")} t ON 'TH' || t.dcode = s.adm2_pcode
        WHERE s.is_target
    """)
    # grid: every target segment x every bucket start of the day
    con.execute(f"""
        CREATE TEMP TABLE grid AS
        SELECT {", ".join(f"seg.{c}" for c in SEGMENT)}, r.ts,
               r.ts + INTERVAL {BUCKET} MINUTE                 AS issue_time,
               r.ts + INTERVAL {horizon} MINUTE                AS target_ts
        FROM seg, (SELECT range AS ts FROM range(TIMESTAMP '{t0}', TIMESTAMP '{t1}', INTERVAL {BUCKET} MINUTE)) r
    """)

    # ---- current state: lags 0..n-1 (bucket ts - k*15 is known at issue time for every k >= 0)
    lag_joins = "\n".join(
        f"LEFT JOIN obs l{k} ON l{k}.from_loc = g.from_loc AND l{k}.to_loc = g.to_loc "
        f"AND l{k}.from_dir = g.from_dir AND l{k}.ts = g.ts - INTERVAL {k * BUCKET} MINUTE"
        for k in range(n_lags)
    )
    lag_cols = ", ".join(f"l{k}.ratio AS ratio_lag{k}" for k in range(n_lags))
    lags_1h = [f"ratio_lag{k}" for k in range(min(4, n_lags))]
    lags_2h = [f"ratio_lag{k}" for k in range(n_lags)]

    def _mean(cols: list[str]) -> str:
        num = " + ".join(f"coalesce({c}, 0)" for c in cols)
        den = " + ".join(f"({c} IS NOT NULL)::INT" for c in cols)
        return f"CASE WHEN ({den}) > 0 THEN ({num}) / ({den}) END"

    con.execute(f"""
        CREATE TEMP TABLE cur AS
        WITH x AS (
            SELECT g.*, {lag_cols},
                   l0.speed AS speed_lag0, l0.level_mean AS level_lag0, l0.n_snaps AS n_snaps_lag0,
                   l0.covered_min AS covered_min_lag0, l0.n_sublinks AS n_sublinks_lag0,
                   l0.flag_jump AS flag_jump_lag0
            FROM grid g
            {lag_joins}
        )
        SELECT x.*,
               {_mean(lags_1h)}                              AS ratio_mean_1h,
               {_mean(lags_2h)}                              AS ratio_mean_2h,
               least({", ".join(lags_1h)})                   AS ratio_min_1h,
               greatest({", ".join(lags_1h)})                AS ratio_max_1h,
               ratio_lag0 - ratio_lag1                       AS ratio_delta_15m,
               ratio_lag0 - ratio_lag3                       AS ratio_delta_45m,
               ({" + ".join(f"({c} IS NOT NULL)::INT" for c in lags_1h)}) AS n_obs_1h,
               ({" + ".join(f"({c} IS NOT NULL)::INT" for c in lags_2h)}) AS n_obs_2h
        FROM x
    """)
    # ---- last observation (any age up to max_age): ASOF join picks the latest obs with ts' <= ts
    con.execute(f"""
        CREATE TEMP TABLE last_obs AS
        SELECT g.from_loc, g.to_loc, g.from_dir, g.ts,
               CASE WHEN date_diff('minute', o.ts, g.ts) <= {max_age} THEN o.ratio END AS last_ratio,
               CASE WHEN date_diff('minute', o.ts, g.ts) <= {max_age}
                    THEN date_diff('minute', o.ts, g.ts) END                          AS minutes_since_obs
        FROM grid g ASOF LEFT JOIN obs o
          ON o.from_loc = g.from_loc AND o.to_loc = g.to_loc AND o.from_dir = g.from_dir AND o.ts <= g.ts
    """)

    # ---- neighbours: state of every segment (with free-flow) at ts, then averaged over edges
    con.execute(f"""
        CREATE TEMP TABLE now_all AS
        WITH r AS (SELECT range AS ts FROM range(TIMESTAMP '{t0}', TIMESTAMP '{t1}', INTERVAL {BUCKET} MINUTE)),
        a AS (SELECT {KEY}, r.ts FROM ff, r)
        SELECT a.*, o0.ratio AS r0,
               {_mean(["o0.ratio", "o1.ratio", "o2.ratio", "o3.ratio"])} AS r1h
        FROM a
        {chr(10).join(f"LEFT JOIN obs o{k} ON o{k}.from_loc = a.from_loc AND o{k}.to_loc = a.to_loc AND o{k}.from_dir = a.from_dir AND o{k}.ts = a.ts - INTERVAL {k * BUCKET} MINUTE" for k in range(4))}
    """)
    con.execute(f"""
        CREATE TEMP TABLE nb AS
        SELECT g.from_loc, g.to_loc, g.from_dir, n.ts,
               avg(n.r0)  FILTER (WHERE g.relation = 'down1') AS down1_ratio_lag0,
               avg(n.r1h) FILTER (WHERE g.relation = 'down1') AS down1_ratio_mean_1h,
               count(n.r0) FILTER (WHERE g.relation = 'down1') AS down1_n,
               avg(n.r0)  FILTER (WHERE g.relation = 'up1')   AS up1_ratio_lag0,
               avg(n.r1h) FILTER (WHERE g.relation = 'up1')   AS up1_ratio_mean_1h,
               count(n.r0) FILTER (WHERE g.relation = 'up1')   AS up1_n,
               avg(n.r0)  FILTER (WHERE g.relation = 'down2') AS down2_ratio_lag0,
               count(n.r0) FILTER (WHERE g.relation = 'down2') AS down2_n
        FROM {_silver("itic_segment_graph.parquet")} g
        JOIN now_all n ON n.from_loc = g.nb_from_loc AND n.to_loc = g.nb_to_loc AND n.from_dir = g.nb_from_dir
        GROUP BY ALL
    """)
    # same road / same district at ts, leaving the segment itself out
    con.execute(f"""
        CREATE TEMP TABLE area AS
        WITH n AS (
            SELECT a.*, s.road_name, s.adm2_pcode
            FROM now_all a JOIN {_silver("itic_segments.parquet")} s USING ({KEY})
        ),
        road AS (SELECT road_name, ts, sum(r0) AS s, count(r0) AS c FROM n WHERE road_name IS NOT NULL GROUP BY ALL),
        dist AS (SELECT adm2_pcode, ts, sum(r0) AS s, count(r0) AS c FROM n GROUP BY ALL)
        SELECT n.from_loc, n.to_loc, n.from_dir, n.ts,
               (road.s - coalesce(n.r0, 0)) / nullif(road.c - (n.r0 IS NOT NULL)::INT, 0) AS road_ratio_lag0,
               (dist.s - coalesce(n.r0, 0)) / nullif(dist.c - (n.r0 IS NOT NULL)::INT, 0) AS district_ratio_lag0
        FROM n
        LEFT JOIN road USING (road_name, ts)
        LEFT JOIN dist USING (adm2_pcode, ts)
    """)

    # ---- weather known at issue time: the value stamped H covers (H-1h, H] and is known at H,
    # so a forecast issued at t uses stamps <= date_trunc('hour', t)
    con.execute(f"""
        CREATE TEMP TABLE wx AS
        SELECT point, time, precipitation AS rain_1h,
               sum(precipitation) OVER w3 AS rain_3h,
               sum(precipitation) OVER w6 AS rain_6h,
               temperature_2m AS temp_c
        FROM {_ref("weather")}
        WINDOW w3 AS (PARTITION BY point ORDER BY time RANGE BETWEEN INTERVAL 2 HOUR PRECEDING AND CURRENT ROW),
               w6 AS (PARTITION BY point ORDER BY time RANGE BETWEEN INTERVAL 5 HOUR PRECEDING AND CURRENT ROW)
    """)

    # ---- assemble
    cal = _ref("calendar_team")
    split_target, split_issue = (
        _split_case("c.target_ts::DATE"),
        _split_case("c.ts::DATE"),
    )
    con.execute(f"""
        CREATE TEMP TABLE gold AS
        WITH c AS (SELECT * FROM cur),
        base AS (
            SELECT c.*, lo.last_ratio, lo.minutes_since_obs,
                   nb.* EXCLUDE (from_loc, to_loc, from_dir, ts),
                   ar.road_ratio_lag0, ar.district_ratio_lag0,
                   s.adm2_pcode, s.weather_point, s.ff_speed, s.length_m, s.is_self_loop, s.road_class,
                   s.from_point_type, s.to_point_type, s.median_sublinks, s.completeness_train_eval,
                   s.district_area_sqkm,
                   s.train_flood_per_day   AS traffy_flood_per_day,
                   s.train_traffic_per_day AS traffy_traffic_per_day,
                   s.train_flood_per_sq_km AS traffy_flood_per_sq_km,
                   s.train_traffic_per_sq_km AS traffy_traffic_per_sq_km,
                   y.ratio AS y_ratio, y.speed AS y_speed, y.n_snaps AS y_n_snaps, y.flag_jump AS y_flag_jump,
                   d1.ratio AS ratio_target_1d, d7.ratio AS ratio_target_7d,
                   {split_target} AS tsplit, {split_issue} AS isplit,
                   ((hour(c.target_ts) * 60 + minute(c.target_ts)) // {BUCKET}) AS target_slot
            FROM c
            JOIN seg s USING ({KEY})
            LEFT JOIN last_obs lo USING ({KEY}, ts)
            LEFT JOIN nb USING ({KEY}, ts)
            LEFT JOIN area ar USING ({KEY}, ts)
            LEFT JOIN obs y  ON y.from_loc = c.from_loc AND y.to_loc = c.to_loc AND y.from_dir = c.from_dir
                            AND y.ts = c.target_ts
            -- same target slot 1 and 7 days earlier: target_ts - 1 day < issue_time, so known
            LEFT JOIN obs d1 ON d1.from_loc = c.from_loc AND d1.to_loc = c.to_loc AND d1.from_dir = c.from_dir
                            AND d1.ts = c.target_ts - INTERVAL 1 DAY
            LEFT JOIN obs d7 ON d7.from_loc = c.from_loc AND d7.to_loc = c.to_loc AND d7.from_dir = c.from_dir
                            AND d7.ts = c.target_ts - INTERVAL 7 DAY
        ),
        cl AS (
            SELECT b.*, k.is_working_day, k.is_weekend, k.is_friday, k.is_holiday, k.is_bank_holiday,
                   k.is_payday, k.is_gov_payday, k.is_payday_25, k.is_month_end_workday, k.is_school_term,
                   k.day_type,
                   k.is_working_day AND NOT k2.is_working_day AS is_day_before_off
            FROM base b
            LEFT JOIN {cal} k  ON k.date  = b.target_ts::DATE
            LEFT JOIN {cal} k2 ON k2.date = b.target_ts::DATE + 1
        ),
        hs AS (
            SELECT cl.*, y_ratio AS yr,
                   h.n, h.s, h.ss, h.level AS h_level,
                   hh.n AS hn, hh.s AS hs_, hh.ss AS hss, hh.level AS hh_level
            FROM cl
            LEFT JOIN read_parquet('{_art("hist_slot").as_posix()}') h
                   ON h.from_loc = cl.from_loc AND h.to_loc = cl.to_loc AND h.from_dir = cl.from_dir
                  AND h.slot = cl.target_slot AND h.is_working_day = cl.is_working_day
            LEFT JOIN read_parquet('{_art("hist_hour").as_posix()}') hh
                   ON hh.from_loc = cl.from_loc AND hh.to_loc = cl.to_loc AND hh.from_dir = cl.from_dir
                  AND hh.hour = hour(cl.target_ts) AND hh.is_working_day = cl.is_working_day
        ),
        lodo AS (   -- leave the row's own target out of the train-window history (train rows only)
            SELECT hs.*,
                   CASE WHEN tsplit = 'train' AND yr IS NOT NULL THEN 1 ELSE 0 END AS own,
                   n  - CASE WHEN tsplit = 'train' AND yr IS NOT NULL THEN 1 ELSE 0 END AS n_slot,
                   hn - CASE WHEN tsplit = 'train' AND yr IS NOT NULL THEN 1 ELSE 0 END AS n_hour
            FROM hs
        ),
        h AS (
            SELECT lodo.*,
                   (s   - own * coalesce(yr, 0)) / nullif(n_slot, 0)     AS m_slot,
                   (ss  - own * coalesce(yr, 0) ^ 2) / nullif(n_slot, 0) AS m2_slot,
                   (hs_ - own * coalesce(yr, 0)) / nullif(n_hour, 0)     AS m_hour,
                   (hss - own * coalesce(yr, 0) ^ 2) / nullif(n_hour, 0) AS m2_hour
            FROM lodo
        ),
        w AS (
            SELECT h.*, wx.rain_1h, wx.rain_3h, wx.rain_6h, wx.temp_c
            FROM h LEFT JOIN wx
              ON wx.point = h.weather_point AND wx.time = date_trunc('hour', h.issue_time)
        )
        SELECT
            {KEY}, adm2_pcode, weather_point, ts, issue_time, target_ts, tsplit AS split,
            -- labels
            y_ratio, y_ratio < {thr} AS y_congested,
            CASE WHEN ratio_lag0 IS NOT NULL THEN ratio_lag0 >= {thr} AND y_ratio < {thr} END AS is_onset,
            y_speed, y_n_snaps, y_flag_jump, y_ratio > {ratio_max} AS y_ratio_gt_max, day_type,
            -- current
            {", ".join(FEATURE_GROUPS["current"])},
            -- history (slot level, hour level when the slot has too few days)
            CASE WHEN n_slot >= {hist_min_n} THEN m_slot ELSE m_hour END                         AS hist_ratio,
            sqrt(greatest(CASE WHEN n_slot >= {hist_min_n} THEN m2_slot - m_slot ^ 2
                               ELSE m2_hour - m_hour ^ 2 END, 0))                                  AS hist_ratio_std,
            CASE WHEN n_slot >= {hist_min_n} THEN n_slot ELSE n_hour END                         AS hist_n,
            CASE WHEN n_slot >= {hist_min_n} THEN h_level ELSE hh_level END                      AS hist_level,
            ratio_target_1d, ratio_target_7d,
            -- time (of the target) + issue hour
            hour(target_ts) AS target_hour, target_slot,
            sin(2 * pi() * target_slot / {SLOTS_PER_DAY}) AS target_slot_sin,
            cos(2 * pi() * target_slot / {SLOTS_PER_DAY}) AS target_slot_cos,
            isodow(target_ts) AS target_dow, hour(issue_time) AS issue_hour,
            -- calendar (of the target date)
            {", ".join(FEATURE_GROUPS["calendar"])},
            -- rain known at issue time
            rain_1h, rain_3h, rain_6h, temp_c,
            -- neighbours
            {", ".join(FEATURE_GROUPS["neighbours"])},
            -- road + traffy
            {", ".join(FEATURE_GROUPS["road"])},
            {", ".join(FEATURE_GROUPS["traffy"])}
        FROM w
        WHERE y_ratio IS NOT NULL         -- no target -> no row (never interpolated)
          AND tsplit IS NOT NULL          -- target outside the study period
          AND tsplit = isplit             -- purge rows that straddle a split boundary
    """)

    stats = con.execute("""
        SELECT count(*), count(*) FILTER (WHERE y_congested), count(*) FILTER (WHERE is_onset),
               count(*) FILTER (WHERE ratio_lag0 IS NULL)
        FROM gold
    """).fetchone()
    n_grid = con.execute("SELECT count(*) FROM grid").fetchone()[0]
    dup = con.execute(
        f"SELECT count(*) - count(DISTINCT ({KEY}, ts)) FROM gold"
    ).fetchone()[0]
    future = con.execute(
        f"SELECT count(*) FROM gold WHERE target_ts <> ts + INTERVAL {horizon} MINUTE "
        f"OR issue_time <> ts + INTERVAL {BUCKET} MINUTE"
    ).fetchone()[0]
    if dup or future:
        con.close()
        raise GoldError(f"{d}: key ซ้ำ {dup} แถว / เวลาไม่ตรงนิยาม {future} แถว")

    out = path("gold") / "itic_features" / f"date={d.isoformat()}" / "part.parquet"
    _copy(con, "SELECT * FROM gold ORDER BY ts, from_loc, to_loc, from_dir", out)
    con.close()
    n_rows, n_cong, n_onset, n_no_lag0 = (plain(v) for v in stats)
    report = {
        "date": d.isoformat(),
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_grid": plain(n_grid),
        "n_rows": n_rows,
        "share_rows_kept": round(n_rows / n_grid, 4) if n_grid else None,
        "share_congested": round(n_cong / n_rows, 4) if n_rows else None,
        "share_onset": round(n_onset / n_rows, 4) if n_rows else None,
        "share_no_current_obs": round(n_no_lag0 / n_rows, 4) if n_rows else None,
        "file": rel(out),
    }
    write_json(path("gold") / "_quality" / f"date={d.isoformat()}.json", report)
    return report


# ---------------------------------------------------------------- step 3: summary
def build_summary() -> dict:
    files = (path("gold") / "itic_features").as_posix() + "/date=*/part.parquet"
    feats = [c for cols in FEATURE_GROUPS.values() for c in cols]
    con = connect()
    by_split = con.execute(f"""
        SELECT split, count(*) AS n_rows, count(DISTINCT ({KEY})) AS n_segments,
               min(target_ts) AS first_target, max(target_ts) AS last_target,
               avg(y_congested::INT) AS share_congested, avg(is_onset::INT) AS share_onset,
               avg(y_ratio) AS mean_y_ratio
        FROM read_parquet('{files}') GROUP BY 1 ORDER BY min(target_ts)
    """).fetchall()
    nulls = con.execute(
        "SELECT "
        + ", ".join(f'avg(("{c}" IS NULL)::INT)' for c in feats)
        + f" FROM read_parquet('{files}')"
    ).fetchone()
    con.close()
    report = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "splits": {
            s: {
                "n_rows": plain(n),
                "n_segments": plain(ns),
                "first_target": plain(a),
                "last_target": plain(b),
                "share_congested": round(plain(c), 4),
                "share_onset": round(plain(o), 4),
                "mean_y_ratio": round(plain(m), 4),
            }
            for s, n, ns, a, b, c, o, m in by_split
        },
        "n_features": len(feats),
        "null_share": {
            c: round(plain(v), 4) for c, v in zip(feats, nulls, strict=True)
        },
    }
    write_json(path("gold") / "_quality" / "summary.json", report)
    write_json(
        path("gold") / "_quality" / "feature_groups.json",
        {"feature_groups": FEATURE_GROUPS, "labels": LABELS, "meta": META},
    )
    return report


# ---------------------------------------------------------------- CLI
def _days(start: str, end: str) -> list[str]:
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]


def _print_summary(r: dict) -> None:
    for s, v in r["splits"].items():
        print(
            f"{s:<5} rows={v['n_rows']:>11,}  segments={v['n_segments']:,}  "
            f"ติด={v['share_congested']:.1%}  เริ่มติดใหม่={v['share_onset']:.1%}"
        )
    worst = sorted(r["null_share"].items(), key=lambda kv: -kv[1])[:6]
    print(f"features={r['n_features']}  null มากสุด: {worst}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--artifacts"]:
        print(json.dumps(build_artifacts(), ensure_ascii=False, indent=1))
    elif args == ["--summary"]:
        _print_summary(build_summary())
    elif len(args) in (1, 2):
        for d in _days(args[0], args[-1]):
            r = build_day(d)
            print(
                f"{d}  rows={r['n_rows']:,}/{r['n_grid']:,}  ติด={r['share_congested']:.1%}  "
                f"onset={r['share_onset']:.1%}  ไม่มีค่าปัจจุบัน={r['share_no_current_obs']:.1%}"
            )
        if len(args) == 2:
            _print_summary(build_summary())
    else:
        sys.exit(
            "usage: python -m bkk_traffic.features.gold --artifacts | --summary | YYYY-MM-DD [YYYY-MM-DD]"
        )
