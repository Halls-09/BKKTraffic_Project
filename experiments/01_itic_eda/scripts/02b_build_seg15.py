"""Resample segment x 10-min snapshots to segment x 15-min buckets (time-weighted, leakage-safe).

Convention
  A snapshot taken at s describes traffic on [s, s+10min)  (state holds until the next snapshot).
  A 15-min bucket [T, T+15min) is the overlap-weighted mean of the snapshots that cover it:

     bucket :00 <- snap :00 (10 min) + snap :10 (5 min)
     bucket :15 <- snap :10 (5 min)  + snap :20 (10 min)
     bucket :30 <- snap :30 (10 min) + snap :40 (5 min)
     bucket :45 <- snap :40 (5 min)  + snap :50 (10 min)

  Every bucket therefore uses exactly 2 snapshots (when none is missing), and every snapshot used
  is taken BEFORE the bucket ends -> the bucket value is available at T + 15 min (available_time).

Output: data/interim/itic_seg15/date=YYYY-MM-DD/*.parquet
"""

import time

import duckdb

t0 = time.time()
con = duckdb.connect()
con.execute("SET preserve_insertion_order = false")
con.execute("""
COPY (
  WITH s AS (
    SELECT from_loc, to_loc, from_dir, snapshot_time AS ts, adm2_pcode, n_sublinks, speed_median, level_mean
    FROM read_parquet('data/interim/itic_seg_snap/*/part.parquet', hive_partitioning = false)
  ),
  -- each snapshot interval [ts, ts+10) touches at most 2 buckets: the one containing ts and the one containing ts+9min
  contrib AS (
    SELECT s.*, b.bucket,
           -- minutes of overlap between [ts, ts+10) and [bucket, bucket+15)
           (least(epoch(s.ts) + 600, epoch(b.bucket) + 900) - greatest(epoch(s.ts), epoch(b.bucket))) / 60 AS w
    FROM s,
    LATERAL (SELECT DISTINCT unnest([time_bucket(INTERVAL 15 MINUTE, s.ts),
                                     time_bucket(INTERVAL 15 MINUTE, s.ts + INTERVAL 9 MINUTE)]) AS bucket) b
  )
  SELECT from_loc, to_loc, from_dir,
         bucket AS ts,
         bucket + INTERVAL 15 MINUTE AS available_time,
         any_value(adm2_pcode) AS adm2_pcode,
         (sum(speed_median * w) / sum(w))::REAL AS speed,
         (sum(level_mean * w) / sum(w))::REAL AS level_mean,
         count(*)::TINYINT AS n_snaps,
         sum(w)::TINYINT AS covered_min,
         sum(n_sublinks)::SMALLINT AS n_sublinks,
         bucket::DATE AS date
  FROM contrib
  WHERE w > 0
  GROUP BY from_loc, to_loc, from_dir, bucket
) TO 'data/interim/itic_seg15' (FORMAT parquet, COMPRESSION zstd, PARTITION_BY (date), OVERWRITE_OR_IGNORE)
""")
print(
    con.sql("""
  SELECT count(*) AS rows, count(DISTINCT ts) AS buckets, count(DISTINCT (from_loc, to_loc, from_dir)) AS segments,
         avg(n_snaps) AS avg_snaps, avg(covered_min) AS avg_covered_min
  FROM read_parquet('data/interim/itic_seg15/*/*.parquet')
""")
    .fetchdf()
    .to_string()
)
print(
    con.sql("""
  SELECT minute(ts) AS bucket_minute, avg(n_snaps) AS avg_snaps, avg(covered_min) AS avg_covered_min, count(*) AS rows
  FROM read_parquet('data/interim/itic_seg15/*/*.parquet') GROUP BY 1 ORDER BY 1
""")
    .fetchdf()
    .to_string()
)
print("done", round(time.time() - t0), "s")
