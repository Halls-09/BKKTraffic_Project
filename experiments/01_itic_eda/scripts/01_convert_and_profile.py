"""Convert raw iTIC daily CSVs to Parquet + segment x snapshot aggregate, and collect per-file quality stats.

Idempotent: a day is skipped when both of its outputs already exist.

Outputs
  data/interim/itic_events/date=YYYY-MM-DD/part.parquet   typed raw rows (header bug fixed)
  data/interim/itic_seg_snap/date=YYYY-MM-DD/part.parquet one row per (segment, direction, snapshot)
  experiments/01_itic_eda/outputs/file_stats.csv          one row per raw file

Run from project root:  uv run python experiments/01_itic_eda/scripts/01_convert_and_profile.py
"""

import glob
import os
import time
from pathlib import Path

import duckdb
import pandas as pd

RAW = "data/raw/real/iTIC_Historical_Traffic"
EV = Path("data/interim/itic_events")
SS = Path("data/interim/itic_seg_snap")
OUT = Path("experiments/01_itic_eda/outputs")
OUT.mkdir(parents=True, exist_ok=True)

# NOTE: the raw header labels column 2 "event_time" and column 3 "event_id",
# but the values are swapped (col 2 = "I637..." id, col 3 = timestamp). We rename here.
COLUMNS = {
    "snapshot_time": "VARCHAR",
    "event_id": "VARCHAR",
    "event_time": "VARCHAR",
    "from_loc": "INTEGER",
    "from_offset": "INTEGER",
    "from_dir": "VARCHAR",
    "to_loc": "INTEGER",
    "to_offset": "INTEGER",
    "to_dir": "VARCHAR",
    "event_code": "VARCHAR",
    "quant_type": "VARCHAR",
    "quantity": "TINYINT",
    "link_speed": "SMALLINT",
    "adm2_pcode": "VARCHAR",
    "adm2_name": "VARCHAR",
    "description": "VARCHAR",
}

con = duckdb.connect()
con.execute("SET preserve_insertion_order = false")
files = sorted(glob.glob(f"{RAW}/*/*.csv"))
stats_path = OUT / "file_stats.csv"
done = set(pd.read_csv(stats_path).file) if stats_path.exists() else set()
rows = []
t0 = time.time()

for i, f in enumerate(files, 1):
    name = os.path.basename(f)
    day = name.removeprefix("itic_bkk_").removesuffix(".csv")
    ev_dir, ss_dir = EV / f"date={day}", SS / f"date={day}"
    if (
        name in done
        and (ev_dir / "part.parquet").exists()
        and (ss_dir / "part.parquet").exists()
    ):
        continue
    ev_dir.mkdir(parents=True, exist_ok=True)
    ss_dir.mkdir(parents=True, exist_ok=True)
    cols = ", ".join(f"'{k}': '{v}'" for k, v in COLUMNS.items())
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE raw AS
        SELECT strptime(snapshot_time, '%Y-%m-%d %H:%M') AS snapshot_time,
               event_id,
               try_strptime(event_time, '%Y-%m-%d %H:%M:%S') AS event_time,
               from_loc, from_offset, from_dir, to_loc, to_offset, to_dir,
               event_code, quant_type, quantity, link_speed, adm2_pcode
        FROM read_csv('{f.replace(os.sep, "/")}', header = true, columns = {{{cols}}})
    """)
    s = con.sql(f"""
        SELECT '{name}' AS file, DATE '{day}' AS date,
            count(*) AS n_rows,
            count(DISTINCT snapshot_time) AS n_snapshots,
            min(snapshot_time) AS first_snapshot, max(snapshot_time) AS last_snapshot,
            count(DISTINCT (from_loc, to_loc, from_dir)) AS n_segments,
            count(*) - count(DISTINCT (snapshot_time, from_loc, from_offset, from_dir, to_loc, to_offset, to_dir)) AS n_exact_dup,
            count(*) - count(DISTINCT event_id) AS n_dup_event_id,
            sum((event_time IS NULL)::INT) AS n_bad_event_time,
            sum((event_time > snapshot_time)::INT) AS n_event_after_snapshot,
            max(epoch(snapshot_time) - epoch(event_time)) AS max_lag_s,
            sum((link_speed IS NULL)::INT) AS n_null_speed,
            sum((link_speed < 0 OR link_speed > 150)::INT) AS n_speed_out_of_range,
            sum((link_speed = 0)::INT) AS n_speed_zero,
            sum((quantity NOT IN (1, 2, 3) OR quantity IS NULL)::INT) AS n_bad_quantity,
            sum((adm2_pcode IS NULL)::INT) AS n_null_district,
            string_agg(DISTINCT event_code, '|') AS event_codes,
            string_agg(DISTINCT quant_type, '|') AS quant_types,
            sum((quantity = 3)::INT) / count(*) AS share_jam
        FROM raw
    """).fetchdf()
    rows.append(s)

    con.execute(
        f"""COPY (SELECT * FROM raw) TO '{(ev_dir / "part.parquet").as_posix()}' (FORMAT parquet, COMPRESSION zstd)"""
    )
    # segment = (from_loc, to_loc, from_dir); exact duplicate sub-links are removed first
    con.execute(f"""
        COPY (
            WITH dedup AS (
                SELECT DISTINCT snapshot_time, from_loc, from_offset, from_dir, to_loc, to_offset, to_dir,
                       quantity, link_speed, adm2_pcode
                FROM raw
            )
            SELECT from_loc, to_loc, from_dir, snapshot_time,
                   any_value(adm2_pcode) AS adm2_pcode,
                   count(*)::SMALLINT AS n_sublinks,
                   median(link_speed)::REAL AS speed_median,
                   avg(link_speed)::REAL AS speed_mean,
                   avg(quantity)::REAL AS level_mean,
                   max(quantity)::TINYINT AS level_max
            FROM dedup
            GROUP BY ALL
        ) TO '{(ss_dir / "part.parquet").as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    print(
        f"[{i:3}/{len(files)}] {name}  rows={int(s.n_rows[0]):,}  snaps={int(s.n_snapshots[0])}  {time.time() - t0:6.0f}s",
        flush=True,
    )

    # checkpoint stats after every file so the script can resume
    old = pd.read_csv(stats_path) if stats_path.exists() else pd.DataFrame()
    pd.concat([old[~old.file.isin([name])] if len(old) else old, s]).sort_values(
        "file"
    ).to_csv(stats_path, index=False)

print("done in", round(time.time() - t0), "s")
