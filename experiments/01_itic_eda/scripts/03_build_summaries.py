"""Build the small summary tables the EDA notebook plots (all heavy work happens here, in DuckDB).

Inputs : data/interim/itic_seg_snap/**, data/interim/itic_segments.parquet, data/raw/real/{Open-Meteo,Bot_holidays}
Outputs: experiments/01_itic_eda/outputs/*.parquet

Definitions used throughout
  segment          = (from_loc, to_loc, from_dir)
  speed            = median link_speed of the sub-links in a 10-min snapshot, then time-weighted to 15 min
  free-flow speed  = 90th percentile of speed per segment, TRAIN period only (2022-06-01..2022-08-23)
  ratio            = speed / free-flow speed;  congested = ratio < 0.5  (proposal definition)
  time unit        = 15-min bucket (time-weighted from 10-min snapshots, see 02b_build_seg15.py);
                     raw-coverage checks (cov_*, sublinks, speed_by_level) stay at the 10-min snapshot level
  eligible segment = >= 1,000 15-min buckets in train (so the free-flow estimate is stable)
"""

import time
from pathlib import Path

import duckdb

OUT = Path("experiments/01_itic_eda/outputs")
OUT.mkdir(parents=True, exist_ok=True)
TRAIN_END, VAL_END = "2022-08-23", "2022-09-06"

con = duckdb.connect("data/interim/eda.duckdb")
con.execute("SET preserve_insertion_order = false")
t0 = time.time()


def save(name: str, sql: str) -> None:
    con.execute(f"COPY ({sql}) TO '{(OUT / name).as_posix()}.parquet' (FORMAT parquet)")
    n = con.execute(
        f"SELECT count(*) FROM '{(OUT / name).as_posix()}.parquet'"
    ).fetchall()[0][0]
    print(f"{name:28s} {n:>9,} rows   {time.time() - t0:5.0f}s", flush=True)


# ---------- base tables ----------
con.execute("""
CREATE OR REPLACE TABLE snap10 AS
SELECT from_loc, to_loc, from_dir, snapshot_time AS ts, adm2_pcode, n_sublinks,
       speed_median AS speed, speed_mean, level_mean, level_max
FROM read_parquet('data/interim/itic_seg_snap/*/part.parquet', hive_partitioning = false)
""")
# analysis unit: segment x 15-min bucket (built by 02b_build_seg15.py)
con.execute("""
CREATE OR REPLACE TABLE snap AS
SELECT from_loc, to_loc, from_dir, ts, adm2_pcode, n_sublinks, speed, level_mean, n_snaps, covered_min
FROM read_parquet('data/interim/itic_seg15/*/*.parquet', hive_partitioning = false)
""")
con.execute(
    "CREATE OR REPLACE TABLE seg AS SELECT * FROM 'data/interim/itic_segments.parquet'"
)
con.execute(f"""
CREATE OR REPLACE TABLE ff AS
SELECT from_loc, to_loc, from_dir,
       quantile_cont(speed, 0.90) AS ff_speed, count(*) AS n_train_snaps
FROM snap WHERE ts < DATE '{TRAIN_END}' + 1
GROUP BY ALL
""")
con.execute("""
CREATE OR REPLACE TABLE cal AS
WITH d AS (SELECT unnest(generate_series(DATE '2022-06-01', DATE '2022-09-30', INTERVAL 1 DAY))::DATE AS date),
     h AS (SELECT date::DATE AS date, holiday_name FROM read_csv('data/raw/real/Bot_holidays/Bot_holidays/holidays_th_2022.csv'))
SELECT d.date, dayofweek(d.date) AS dow, h.holiday_name,
       CASE WHEN h.date IS NOT NULL THEN 'holiday' WHEN dayofweek(d.date) IN (0, 6) THEN 'weekend' ELSE 'workday' END AS day_type
FROM d LEFT JOIN h USING (date)
""")
# nearest of the 3 Open-Meteo points to each segment midpoint
con.execute("""
CREATE OR REPLACE TABLE wpt AS SELECT DISTINCT point, latitude AS lat, longitude AS lon
FROM read_csv('data/raw/real/Open-Meteo/openmeteo_hourly_2022-06_09.csv')
""")
con.execute("""
CREATE OR REPLACE TABLE seg_point AS
SELECT from_loc, to_loc, from_dir, arg_min(point, (mid_lat - w.lat)^2 + (mid_lon - w.lon)^2) AS point
FROM seg, wpt w WHERE mid_lat IS NOT NULL GROUP BY ALL
""")
# rain DURING the hour that starts at `hour` = value stamped hour+1 (Open-Meteo stamps the end of the hour)
con.execute("""
CREATE OR REPLACE TABLE rain AS
SELECT point, (time - INTERVAL 1 HOUR) AS hour, precipitation AS rain_mm
FROM read_csv('data/raw/real/Open-Meteo/openmeteo_hourly_2022-06_09.csv')
""")
con.execute(f"""
CREATE OR REPLACE TABLE obs AS
SELECT s.*, f.ff_speed, s.speed / f.ff_speed AS ratio, (s.speed / f.ff_speed < 0.5) AS congested,
       s.ts::DATE AS date, hour(s.ts) AS hr, c.dow, c.day_type,
       CASE WHEN s.ts::DATE <= DATE '{TRAIN_END}' THEN 'train'
            WHEN s.ts::DATE <= DATE '{VAL_END}' THEN 'val' ELSE 'test' END AS split
FROM snap s
JOIN ff f USING (from_loc, to_loc, from_dir)
JOIN cal c ON c.date = s.ts::DATE
WHERE f.n_train_snaps >= 1000
""")
print("base tables", round(time.time() - t0), "s", flush=True)

# ---------- 1. coverage ----------
save(
    "cov_snapshot",
    """
SELECT ts, ts::DATE AS date, hour(ts) * 60 + minute(ts) AS minute_of_day, count(*) AS n_segments
FROM snap10 GROUP BY ALL""",
)
save(
    "cov_segment",
    """
WITH tot AS (SELECT count(DISTINCT ts) AS n_ts FROM snap10)
SELECT s.from_loc, s.to_loc, s.from_dir, count(*) AS n_snaps, count(*) / any_value(tot.n_ts) AS completeness,
       count(DISTINCT ts::DATE) AS n_days
FROM snap10 s, tot GROUP BY ALL""",
)
save(
    "cov_hour",
    """
WITH per_ts AS (SELECT ts, count(*) AS n FROM snap10 GROUP BY ts),
     segs AS (SELECT count(*) AS n FROM (SELECT DISTINCT from_loc, to_loc, from_dir FROM snap10))
SELECT hour(ts) AS hr, avg(per_ts.n) / any_value(segs.n) AS share_segments_reporting
FROM per_ts, segs GROUP BY 1 ORDER BY 1""",
)
save("sublinks", "SELECT n_sublinks, count(*) AS n FROM snap10 GROUP BY 1")

# ---------- 2. distributions ----------
save(
    "dist_speed",
    "SELECT round(speed)::INT AS speed, count(*) AS n FROM snap GROUP BY 1",
)
save(
    "dist_ratio",
    "SELECT round(least(ratio, 2) * 50) / 50 AS ratio_bin, count(*) AS n FROM obs GROUP BY 1",
)
save("dist_ff", "SELECT * FROM ff")
save(
    "speed_by_level",
    """
SELECT level_max, quantile_cont(speed, [0.05, 0.25, 0.5, 0.75, 0.95]) AS q, count(*) AS n FROM snap10 GROUP BY 1""",
)

# ---------- 3. temporal ----------
save(
    "hourly_profile",
    """
SELECT day_type, hr, avg(ratio) AS mean_ratio, avg(congested::INT) AS share_congested, count(*) AS n
FROM obs GROUP BY ALL""",
)
save(
    "dow_hour",
    """
SELECT dow, hr, avg(congested::INT) AS share_congested FROM obs WHERE day_type <> 'holiday' GROUP BY ALL""",
)
save(
    "daily",
    """
SELECT date, any_value(day_type) AS day_type, any_value(split) AS split,
       avg(congested::INT) FILTER (WHERE hr BETWEEN 6 AND 21) AS share_congested_day,
       avg(congested::INT) FILTER (WHERE hr BETWEEN 16 AND 19) AS share_congested_eve,
       avg(ratio) AS mean_ratio, count(*) AS n
FROM obs GROUP BY date""",
)
save(
    "daily_rain",
    "SELECT hour::DATE AS date, point, sum(rain_mm) AS rain_mm FROM rain GROUP BY ALL",
)
save(
    "bucket_balance",
    """
SELECT minute(ts) AS bucket_minute, avg(n_snaps) AS avg_snaps, avg(covered_min) AS avg_covered_min,
       avg((n_snaps = 2)::INT) AS share_two_snaps, count(*) AS n
FROM snap GROUP BY 1""",
)

# ---------- 4. rain ----------
save(
    "rain_hour",
    """
WITH h AS (
  SELECT o.date, o.hr, p.point, avg(o.congested::INT) AS share_congested, avg(o.ratio) AS mean_ratio, count(*) AS n
  FROM obs o JOIN seg_point p USING (from_loc, to_loc, from_dir)
  WHERE o.day_type = 'workday'
  GROUP BY ALL)
SELECT h.*, r.rain_mm FROM h JOIN rain r ON r.point = h.point AND r.hour = h.date + to_hours(h.hr)""",
)

# ---------- 5. spatial ----------
save(
    "seg_profile",
    """
SELECT o.from_loc, o.to_loc, o.from_dir, any_value(s.road_name) AS road_name, any_value(s.adm2_name) AS district,
       any_value(s.mid_lat) AS lat, any_value(s.mid_lon) AS lon, any_value(o.ff_speed) AS ff_speed,
       avg(o.ratio) FILTER (WHERE o.day_type = 'workday' AND o.hr BETWEEN 17 AND 19) AS ratio_eve_rush,
       avg(o.congested::INT) FILTER (WHERE o.day_type = 'workday' AND o.hr BETWEEN 17 AND 19) AS cong_eve_rush,
       avg(o.congested::INT) AS cong_all, count(*) AS n
FROM obs o JOIN seg s USING (from_loc, to_loc, from_dir) GROUP BY o.from_loc, o.to_loc, o.from_dir""",
)
save(
    "district_profile",
    """
SELECT s.adm2_name AS district, avg(o.congested::INT) FILTER (WHERE o.day_type = 'workday' AND o.hr BETWEEN 17 AND 19) AS cong_eve_rush,
       avg(o.congested::INT) AS cong_all, count(DISTINCT (o.from_loc, o.to_loc, o.from_dir)) AS n_segments
FROM obs o JOIN seg s USING (from_loc, to_loc, from_dir) GROUP BY 1""",
)

# ---------- 6. persistence & transitions (lags 15, 30, 60, 120 min) ----------
# 10% sample of segments (deterministic hash) keeps the self-join small
con.execute("""
CREATE OR REPLACE TABLE samp AS
SELECT from_loc, to_loc, from_dir, ts, ratio, congested, split, hr FROM obs
WHERE hash(from_loc, to_loc, from_dir) % 10 = 0
""")
con.execute(
    "CREATE OR REPLACE TABLE pairs (r0 DOUBLE, r1 DOUBLE, c0 BOOLEAN, c1 BOOLEAN, lag_min INT, split VARCHAR, hr INT)"
)
for lag in (15, 30, 60, 120):
    con.execute(f"""
    INSERT INTO pairs
    SELECT a.ratio, b.ratio, a.congested, b.congested, {lag}, a.split, a.hr
    FROM samp a JOIN samp b
      ON a.from_loc = b.from_loc AND a.to_loc = b.to_loc AND a.from_dir = b.from_dir
     AND b.ts = a.ts + INTERVAL {lag} MINUTE
    """)
save(
    "persistence",
    """
SELECT lag_min, corr(r0, r1) AS corr_ratio, avg(abs(r0 - r1)) AS mae_persistence,
       avg(c1::INT) FILTER (WHERE NOT c0) AS p_onset, avg(c1::INT) FILTER (WHERE c0) AS p_stay, count(*) AS n
FROM pairs GROUP BY 1""",
)
save(
    "onset_by_split",
    """
SELECT split, avg(c1::INT) AS share_congested_target, avg(c1::INT) FILTER (WHERE NOT c0) AS p_onset,
       avg((c1 AND NOT c0)::INT) AS share_onset_rows, count(*) AS n
FROM pairs WHERE lag_min = 60 GROUP BY 1""",
)
save(
    "onset_by_hour",
    """
SELECT hr, avg(c1::INT) FILTER (WHERE NOT c0) AS p_onset, avg(c1::INT) FILTER (WHERE c0) AS p_stay
FROM pairs WHERE lag_min = 60 GROUP BY 1""",
)

# ---------- 7. plausibility / outliers ----------
save(
    "speed_jumps",
    """
WITH j AS (
  SELECT speed - lag(speed) OVER w AS dv, epoch(ts) - epoch(lag(ts) OVER w) AS dt
  FROM snap WINDOW w AS (PARTITION BY from_loc, to_loc, from_dir ORDER BY ts))
SELECT round(dv / 5) * 5 AS dv_bin, count(*) AS n FROM j WHERE dt = 900 GROUP BY 1""",
)
save(
    "flat_segments",
    """
SELECT from_loc, to_loc, from_dir, count(*) AS n, stddev(speed) AS sd, min(speed) AS mn, max(speed) AS mx
FROM snap GROUP BY ALL HAVING count(*) >= 1000 AND stddev(speed) < 1""",
)

# ---------- 8. event study: heavy-flood days vs same weekday ----------
save(
    "event_days",
    """
SELECT date, hr, dow, avg(congested::INT) AS share_congested FROM obs
WHERE dow IN (dayofweek(DATE '2022-07-21'), dayofweek(DATE '2022-09-11')) AND day_type <> 'holiday'
GROUP BY ALL""",
)

print("all done", round(time.time() - t0), "s")
