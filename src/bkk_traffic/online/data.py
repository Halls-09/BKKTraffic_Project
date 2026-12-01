"""Historical profile refresh + feature rows exactly as they are known at a given time.

The gold table already holds every column of a row except the historical profile, which in a
live system depends on how much history has been seen. The profile is therefore materialised in
the online DB (refreshed nightly from outcomes known by then) and joined in at read time, using the
same definitions as bkk_traffic.features_2 (out-of-fold training rows use the same group keys):

    hist_*_t60  profile of the TARGET slot   (segment, target hour/minute, day type)
    hist_*_t    profile of the CURRENT slot  (segment, hour/minute of ts, day type)
    a cell with fewer than MIN_OBS outcomes is NULL
"""

from __future__ import annotations

from datetime import datetime, timedelta

import duckdb
import polars as pl

from bkk_traffic.online import settings as S

MIN_OBS = 2  # bkk_traffic.features_2.MIN_HIST_OBS


def refresh_profile(con: duckdb.DuckDBPyConnection, cutoff: datetime) -> int:
    """Profile from every outcome whose target bucket ended by `cutoff` (target_ts + 15 min <= cutoff)."""
    con.execute(
        f"""CREATE OR REPLACE TABLE profile AS
            SELECT seg_id, target_hour AS h, target_minute AS m, day_type,
                   sum(target_congested::INT)::DOUBLE AS sy, sum(target_ratio)::DOUBLE AS sr,
                   sum(target_speed_kmh)::DOUBLE AS ss, count(*) AS n
            FROM {S.TABLE}
            WHERE target_congested IS NOT NULL AND target_ts + INTERVAL 15 MINUTE <= ?
            GROUP BY ALL""",
        [cutoff],
    )
    n = int(con.execute("SELECT coalesce(sum(n), 0) FROM profile").fetchone()[0])
    con.execute("INSERT INTO profile_meta VALUES (?, ?, now())", [cutoff, n])
    return n


def profile_cutoff(con: duckdb.DuckDBPyConnection) -> datetime | None:
    r = con.execute("SELECT max(cutoff) FROM profile_meta").fetchone()
    return r[0] if r else None


def _h(alias: str, col: str) -> str:
    return (
        f"CASE WHEN {alias}.n >= {MIN_OBS} THEN ({alias}.{col} / {alias}.n)::FLOAT END"
    )


ROWS_SQL = f"""
SELECT f.* REPLACE (
    {_h("p60", "sy")} AS hist_pct_congested_t60,
    {_h("p60", "sr")} AS hist_avg_ratio_t60,
    {_h("p60", "ss")} AS hist_avg_speed_t60,
    {_h("p0", "sy")} AS hist_pct_congested_t,
    {_h("p0", "sr")} AS hist_avg_ratio_t,
    {_h("p0", "ss")} AS hist_avg_speed_t,
    (f.ratio - {_h("p0", "sr")})::FLOAT AS ratio_vs_hist_t,
    (f.speed_kmh - {_h("p0", "ss")})::FLOAT AS speed_vs_hist_t
)
FROM (SELECT * FROM {S.TABLE} WHERE ts >= {{ts_from}} AND ts < {{ts_to}}) f
LEFT JOIN profile p60 ON p60.seg_id = f.seg_id AND p60.h = f.target_hour AND p60.m = f.target_minute
                     AND p60.day_type = f.day_type
LEFT JOIN profile p0 ON p0.seg_id = f.seg_id AND p0.h = f.hour AND p0.m = f.minute AND p0.day_type = f.day_type
ORDER BY f.ts, f.seg_id
"""


def rows(
    con: duckdb.DuckDBPyConnection, ts_from: datetime, ts_to: datetime
) -> pl.DataFrame:
    """Rows with ts in [ts_from, ts_to), every column of gold, profile columns as of the current profile.

    target_* columns are outcomes: use them only when ts + 75 min <= now (see service.learn).
    """
    # relation API (no extra Arrow copy); the bounds are datetimes, formatted by ts_literal
    sql = ROWS_SQL.format(ts_from=S.ts_literal(ts_from), ts_to=S.ts_literal(ts_to))
    return con.sql(sql).pl()


class RowCache:
    """Replay helper: load a whole day once per profile version instead of one query per tick."""

    def __init__(self) -> None:
        self.window: tuple[datetime, datetime] | None = None
        self.df: pl.DataFrame | None = None

    def invalidate(self) -> None:
        self.window, self.df = None, None

    def get(
        self, con: duckdb.DuckDBPyConnection, ts_from: datetime, ts_to: datetime
    ) -> pl.DataFrame:
        if self.window is None or ts_from < self.window[0] or ts_to > self.window[1]:
            # the day of ts_to covers this tick's scoring rows; 2 h back covers the learning rows
            # (ts = now - 75 min) right after midnight; 1 h forward avoids a reload at 23:45
            day = datetime(ts_to.year, ts_to.month, ts_to.day)
            if ts_to == day:  # [23:45, 00:00) belongs to the previous day
                day -= timedelta(days=1)
            lo, hi = day - timedelta(hours=2), day + timedelta(days=1, hours=1)
            lo = min(lo, ts_from)  # a long learning gap (e.g. after downtime)
            self.window, self.df = (lo, hi), rows(con, lo, hi)
        return self.df.filter((pl.col("ts") >= ts_from) & (pl.col("ts") < ts_to))
