"""Phase-2b causal features: "how is today different from normal?"

Built once into data/derived_2b.duckdb (table `derived`, one row per gold (seg_id, ts)).
The gold database is only ATTACHed read-only.

Every feature uses information available at prediction time `ts`:

  rec14_pct_t60, rec14_ratio_t60, rec14_n_t60
        recent profile of the TARGET slot (same time of day, same day class
        workday/off-day) over the 14 calendar days BEFORE the target date
  rec14_pct_t, rec14_ratio_t
        same, for the current slot
  lag1d_ratio_t60, lag1d_cong_t60   the target slot exactly 1 day earlier  (ts - 23 h)
  lag7d_ratio_t60, lag7d_cong_t60   the target slot exactly 7 days earlier
  anom_t            ratio now − rec14_ratio_t            (this road vs its recent normal)
  anom_roll_1h      mean anom_t over the last hour (4 slots) of this road
  anom_today        mean anom_t since midnight today for this road
  district_anom_t   mean anom_t over all roads of the district at ts
  district_cong_anom_t  mean (congested now − rec14_pct_t) over the district at ts
  city_anom_t       mean anom_t over the whole city at ts

Observations = every gold row's current state at ts, plus target observations at
target_ts (both are real measurements at their own timestamp).
"""

from __future__ import annotations

import time

import duckdb

from bkk_traffic.config_2 import DB_PATH, DERIVED_DB_PATH, FEATURES_TABLE

DERIVED_FEATURES = {
    "recent": [
        "rec14_pct_t60",
        "rec14_ratio_t60",
        "rec14_n_t60",
        "rec14_pct_t",
        "rec14_ratio_t",
        "lag1d_ratio_t60",
        "lag1d_cong_t60",
        "lag7d_ratio_t60",
        "lag7d_cong_t60",
    ],
    "anomaly": [
        "anom_t",
        "anom_roll_1h",
        "anom_today",
        "district_anom_t",
        "district_cong_anom_t",
        "city_anom_t",
    ],
}

_G = FEATURES_TABLE.replace("gold.", "g.gold.")

_STEPS = [
    (
        "calendar",
        f"""
        CREATE OR REPLACE TABLE cal AS
        SELECT target_ts::DATE AS d,
               CASE WHEN any_value(day_type) = 'workday' THEN 'W' ELSE 'O' END AS dclass
        FROM {_G} GROUP BY 1""",
    ),
    (
        "segment districts",
        f"""
        CREATE OR REPLACE TABLE segdist AS
        SELECT seg_id, any_value(district) AS district FROM {_G} GROUP BY 1""",
    ),
    (
        "observations",
        f"""
        CREATE OR REPLACE TABLE obs AS
        WITH u AS (
            SELECT seg_id, ts, ratio AS r, is_congested::INT AS c FROM {_G}
            UNION ALL
            SELECT seg_id, target_ts, target_ratio, target_congested::INT FROM {_G}
            WHERE target_congested IS NOT NULL
        )
        SELECT u.seg_id, u.ts, any_value(r) AS r, any_value(c) AS c,
               u.ts::DATE AS d, hour(u.ts) AS h, minute(u.ts) AS m, cal.dclass
        FROM u JOIN cal ON cal.d = u.ts::DATE
        GROUP BY u.seg_id, u.ts, cal.dclass""",
    ),
    (
        "recent 14-day profile",
        """
        CREATE OR REPLACE TABLE rec AS
        SELECT seg_id, d, h, m,
               avg(c) OVER w AS rec14_pct, avg(r) OVER w AS rec14_ratio, count(*) OVER w AS rec14_n
        FROM obs
        WINDOW w AS (PARTITION BY seg_id, h, m, dclass ORDER BY d
                     RANGE BETWEEN INTERVAL 14 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING)""",
    ),
    (
        "anomalies",
        """
        CREATE OR REPLACE TABLE anom AS
        WITH a0 AS (
            SELECT o.seg_id, o.ts, o.d, s.district,
                   o.r - rec.rec14_ratio AS anom, o.c - rec.rec14_pct AS canom
            FROM obs o
            JOIN rec USING (seg_id, d, h, m)
            JOIN segdist s USING (seg_id)
        )
        SELECT seg_id, ts, anom AS anom_t,
               avg(anom) OVER (PARTITION BY seg_id ORDER BY ts
                               RANGE BETWEEN INTERVAL 45 MINUTES PRECEDING AND CURRENT ROW)
                   AS anom_roll_1h,
               avg(anom) OVER (PARTITION BY seg_id, d ORDER BY ts
                               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS anom_today,
               avg(anom) OVER (PARTITION BY district, ts) AS district_anom_t,
               avg(canom) OVER (PARTITION BY district, ts) AS district_cong_anom_t,
               avg(anom) OVER (PARTITION BY ts) AS city_anom_t
        FROM a0""",
    ),
    (
        "final join",
        f"""
        CREATE OR REPLACE TABLE derived AS
        SELECT f.seg_id, f.ts,
               r60.rec14_pct::FLOAT AS rec14_pct_t60, r60.rec14_ratio::FLOAT AS rec14_ratio_t60,
               r60.rec14_n::SMALLINT AS rec14_n_t60,
               r0.rec14_pct::FLOAT AS rec14_pct_t, r0.rec14_ratio::FLOAT AS rec14_ratio_t,
               l1.r::FLOAT AS lag1d_ratio_t60, l1.c::TINYINT AS lag1d_cong_t60,
               l7.r::FLOAT AS lag7d_ratio_t60, l7.c::TINYINT AS lag7d_cong_t60,
               a.anom_t::FLOAT AS anom_t, a.anom_roll_1h::FLOAT AS anom_roll_1h,
               a.anom_today::FLOAT AS anom_today, a.district_anom_t::FLOAT AS district_anom_t,
               a.district_cong_anom_t::FLOAT AS district_cong_anom_t,
               a.city_anom_t::FLOAT AS city_anom_t
        FROM (SELECT seg_id, ts, target_ts FROM {_G}) f
        LEFT JOIN rec r60 ON r60.seg_id = f.seg_id AND r60.d = f.target_ts::DATE
             AND r60.h = hour(f.target_ts) AND r60.m = minute(f.target_ts)
        LEFT JOIN rec r0 ON r0.seg_id = f.seg_id AND r0.d = f.ts::DATE
             AND r0.h = hour(f.ts) AND r0.m = minute(f.ts)
        LEFT JOIN obs l1 ON l1.seg_id = f.seg_id AND l1.ts = f.target_ts - INTERVAL 1 DAY
        LEFT JOIN obs l7 ON l7.seg_id = f.seg_id AND l7.ts = f.target_ts - INTERVAL 7 DAY
        LEFT JOIN anom a ON a.seg_id = f.seg_id AND a.ts = f.ts""",
    ),
    (
        "cleanup",
        (
            "DROP TABLE obs; DROP TABLE rec; DROP TABLE anom; DROP TABLE cal; "
            "DROP TABLE segdist"
        ),
    ),
]


def build(force: bool = False, verbose: bool = True) -> None:
    """Create data/derived_2b.duckdb (≈2–5 min). Skips if it already exists unless force."""
    if DERIVED_DB_PATH.exists() and not force:
        if verbose:
            print(f"{DERIVED_DB_PATH.name} exists - skip (force=True to rebuild)")
        return
    tmp = DERIVED_DB_PATH.with_suffix(".tmp.duckdb")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    try:
        con.sql("SET enable_progress_bar = false")
    except duckdb.Error:
        pass
    con.sql(f"ATTACH '{DB_PATH.as_posix()}' AS g (READ_ONLY)")
    t_all = time.time()
    for name, sql in _STEPS:
        t0 = time.time()
        con.sql(sql)
        if verbose:
            print(f"  {name:<24} {time.time() - t0:6.1f}s")
    n = con.sql("SELECT count(*) FROM derived").fetchall()[0][0]
    con.close()
    tmp.replace(DERIVED_DB_PATH)
    if verbose:
        print(f"built {DERIVED_DB_PATH.name}: {n:,} rows in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    build()
