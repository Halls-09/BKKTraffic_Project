"""Quick profile of a single iTIC day file to understand the columns."""

import time

import duckdb

t = time.time()
con = duckdb.connect()
f = "data/raw/real/iTIC_Historical_Traffic/6-jun/itic_bkk_2022-06-01.csv"
con.execute(
    f"create table d as select * from read_csv('{f}', header=true, all_varchar=true)"
)
q = lambda s: print(con.sql(s).fetchdf().to_string(), "\n")
print("load", round(time.time() - t, 1), "s")
q(
    "select count(*) n, count(distinct snapshot_time) snaps, min(snapshot_time), max(snapshot_time), count(distinct event_time) ids, count(distinct from_loc||'-'||to_loc||'-'||from_dir) seg_dir from d"
)
q(
    "select event_code, quant_type, count(*) n from d group by all order by n desc limit 15"
)
q(
    "select quantity, round(avg(link_speed::int),1) mean_speed, count(*) n from d group by 1 order by 1 limit 12"
)
q(
    "select min(link_speed::int) mn, approx_quantile(link_speed::int,[0.01,0.25,0.5,0.75,0.99]) q, max(link_speed::int) mx, sum((link_speed is null)::int) nulls from d"
)
q("select from_dir, to_dir, count(*) n from d group by all")
q("select snapshot_time, count(*) n from d group by 1 order by 1 limit 6")
q("select snapshot_time, count(*) n from d group by 1 order by n limit 5")
q(
    "select count(distinct adm2_pcode) districts, sum((adm2_pcode is null)::int) null_district from d"
)
q(
    "select approx_quantile(epoch(strptime(snapshot_time,'%Y-%m-%d %H:%M')) - epoch(strptime(event_id,'%Y-%m-%d %H:%M:%S')), [0,0.5,0.99,1]) lag_s from d"
)
q(
    "select count(*) - count(distinct (snapshot_time, from_loc, from_offset, to_loc, to_offset, from_dir)) dup_rows from d"
)
q(
    "select count(*) groups_with_multi_rows from (select snapshot_time, from_loc, to_loc, from_dir, count(*) c from d group by all having c>1)"
)
q(
    "select snapshot_time, event_time, from_loc, from_offset, from_dir, to_loc, to_offset, to_dir, quantity, link_speed from d where from_loc='53935' and to_loc='53936' order by snapshot_time limit 8"
)
