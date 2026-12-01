"""Build one row per segment (from_loc, to_loc, from_dir) with names, district and coordinates.

`description` in the raw file is "<road name>,<level L/M/H>,<from name>,<to name>"; the 2nd field is the
traffic level (same as `quantity`), so it is dropped here. Coordinates come from the full TMC table
because ~2% of location codes are missing from bkk_location_codes.csv.

Output: data/interim/itic_segments.parquet
"""

import duckdb

RAW = "data/raw/real/iTIC_Historical_Traffic/*/*.csv"
TMC = "data/raw/real/iTIC_Location_Table/iTIC Location Table/location_table_en_TMC.csv"
BKK = "data/raw/real/iTIC_Location_Table/iTIC Location Table/bkk_location_codes.csv"

con = duckdb.connect()
con.execute(f"""
COPY (
  WITH raw AS (
    SELECT from_loc::INT AS from_loc, to_loc::INT AS to_loc, from_dir, adm2_pcode, adm2_name,
           split_part(description, ',', 1) AS road_name,
           split_part(description, ',', 3) AS from_name,
           split_part(description, ',', 4) AS to_name,
           count(*) AS n_rows
    FROM read_csv('{RAW}', header = true, all_varchar = true)
    GROUP BY ALL
  ),
  seg AS (
    SELECT from_loc, to_loc, from_dir,
           arg_max(adm2_pcode, n_rows) AS adm2_pcode, arg_max(adm2_name, n_rows) AS adm2_name,
           arg_max(road_name, n_rows) AS road_name, arg_max(from_name, n_rows) AS from_name,
           arg_max(to_name, n_rows) AS to_name, sum(n_rows) AS n_rows_total,
           count(DISTINCT adm2_pcode) AS n_district_labels
    FROM raw GROUP BY ALL
  ),
  tmc AS (SELECT "LOCATION CODE" AS loc, LATITUDE AS lat, LONGITUDE AS lon FROM read_csv('{TMC}'))
  SELECT s.*,
         f.lat AS from_lat, f.lon AS from_lon, t.lat AS to_lat, t.lon AS to_lon,
         (f.lat + t.lat) / 2 AS mid_lat, (f.lon + t.lon) / 2 AS mid_lon,
         s.from_loc IN (SELECT loc_code FROM read_csv('{BKK}')) AS from_in_bkk_table,
         s.to_loc IN (SELECT loc_code FROM read_csv('{BKK}')) AS to_in_bkk_table
  FROM seg s LEFT JOIN tmc f ON f.loc = s.from_loc LEFT JOIN tmc t ON t.loc = s.to_loc
) TO 'data/interim/itic_segments.parquet' (FORMAT parquet)
""")
print(
    con.sql("""SELECT count(*) segments, sum((mid_lat IS NULL)::INT) no_coords,
                 sum((NOT from_in_bkk_table OR NOT to_in_bkk_table)::INT) not_in_bkk_table,
                 sum((n_district_labels > 1)::INT) multi_district
                 FROM 'data/interim/itic_segments.parquet'""")
    .fetchdf()
    .to_string()
)
