"""Silver: clean iTIC events -> segment x 15-minute buckets, plus segment statistics.

Unit of analysis (proposal 0): one row per directed road segment x 15-minute bucket.
    segment = (from_loc, to_loc, from_dir)

Step 1, per day (build_day):
  a. events -> segment x snapshot: median link_speed over the segment's sub-links
     (median, not mean: one odd sub-link should not move the segment; EDA 2.x)
  b. snapshot (every 10 min) -> 15-min bucket, weighted by minutes of overlap.
     A snapshot at s describes [s, s+10); bucket [T, T+15) = overlap-weighted mean:
         :00 <- :00 x10 + :10 x5      :15 <- :10 x5 + :20 x10
         :30 <- :30 x10 + :40 x5      :45 <- :40 x5 + :50 x10
     so every bucket uses 2 snapshots (when none is missing) and every snapshot used is taken
     before the bucket ends -> the value is known at available_time = T + 15 min (no leakage).
  c. flag_jump: |speed - speed of the previous bucket| > jump_kmh (proposal 4.2 plausibility;
     flagged, never deleted). The 00:00 bucket is compared with 23:45 of the previous day,
     rebuilt from that day's events, so days can be built in any order.

  Only buckets that have data are stored. The full segment x time grid (with explicit gaps)
  is built in the gold step, where lag features need it.

Step 2, all days (build_segment_stats):
  * itic_segment_stats.parquet: per segment, completeness in the train window during the
    evaluation hours, number of train buckets, district, and `is_target` (config D3/D4).
    Segments that are not targets stay in silver: they still feed neighbour features.
  * itic_snapshot_coverage.parquet: every expected 10-min snapshot, present or not, so gold can
    tell "the feed was down" apart from "no probe on this segment".

Output:
    data/silver/itic_seg15/date=YYYY-MM-DD/part.parquet
    data/silver/_quality/itic_seg15/date=YYYY-MM-DD.json
    data/silver/itic_segment_stats.parquet
    data/silver/itic_snapshot_coverage.parquet

Run without Airflow:
    uv run python -m bkk_traffic.transform.itic_15min 2022-06-01             # one day
    uv run python -m bkk_traffic.transform.itic_15min 2022-06-01 2022-09-30  # range + stats
    uv run python -m bkk_traffic.transform.itic_15min --stats                # stats only
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandera.polars as pa
import polars as pl

from bkk_traffic.config import load_config, path
from bkk_traffic.ingest.common import connect, plain, rel, write_json

SEGMENT = ("from_loc", "to_loc", "from_dir")
BUCKET_MIN = 15


class TransformError(RuntimeError):
    """The output of a transform broke its contract: do not publish it."""


# ---------------------------------------------------------------- helpers
def _day(day: date | str) -> date:
    return day if isinstance(day, date) else date.fromisoformat(day)


def _events_file(d: date) -> Path:
    return path("silver") / "itic_events" / f"date={d.isoformat()}" / "part.parquet"


def _cfg() -> dict:
    return load_config()["transform"]["itic"]


def contract() -> pa.DataFrameSchema:
    """What every row of silver itic_seg15 is guaranteed to look like."""
    seg = load_config()["itic"]["snapshot_minutes"]
    lo, hi = load_config()["validate"]["itic"]["speed_range"]
    return pa.DataFrameSchema(
        {
            "from_loc": pa.Column(pl.Int32, nullable=False),
            "to_loc": pa.Column(pl.Int32, nullable=False),
            "from_dir": pa.Column(
                pl.Utf8, pa.Check.isin(["positive", "negative"]), nullable=False
            ),
            "ts": pa.Column(
                pl.Datetime("us"),
                pa.Check(
                    lambda d: d.lazyframe.select(
                        pl.col(d.key).dt.minute() % BUCKET_MIN == 0
                    )
                ),
                nullable=False,
            ),
            "available_time": pa.Column(pl.Datetime("us"), nullable=False),
            "adm2_pcode": pa.Column(pl.Utf8, nullable=False),
            "speed": pa.Column(pl.Float32, pa.Check.in_range(lo, hi), nullable=False),
            "level_mean": pa.Column(
                pl.Float32, pa.Check.in_range(1, 3), nullable=False
            ),
            # a 15-min bucket overlaps at most 2 snapshots of 10 min
            "n_snaps": pa.Column(pl.Int8, pa.Check.isin([1, 2]), nullable=False),
            "covered_min": pa.Column(
                pl.Int8, pa.Check.isin([5, 10, 15]), nullable=False
            ),
            "n_sublinks": pa.Column(pl.Int16, pa.Check.ge(1), nullable=False),
            "prev_speed": pa.Column(pl.Float32, nullable=True),
            "flag_jump": pa.Column(pl.Boolean, nullable=False),
            "date": pa.Column(pl.Date, nullable=False),
        },
        checks=[
            pa.Check(
                lambda d: d.lazyframe.select(
                    pl.col("available_time")
                    == pl.col("ts") + pl.duration(minutes=BUCKET_MIN)
                ),
                name="available_time_is_bucket_end",
            ),
        ],
        unique=[*SEGMENT, "ts"],
        strict=True,
        description=f"segment x {BUCKET_MIN}-min buckets from {seg}-min snapshots",
    )


# ---------------------------------------------------------------- step 1: one day
_SEG_SNAP = """
    SELECT from_loc, to_loc, from_dir, snapshot_time AS ts,
           any_value(adm2_pcode)    AS adm2_pcode,
           count(*)                 AS n_sublinks,
           median(link_speed)       AS speed,
           avg(quantity)            AS level_mean
    FROM read_parquet({files})
    WHERE snapshot_time >= TIMESTAMP '{since}'
    GROUP BY ALL
"""

_TO_BUCKETS = """
    SELECT s.*, b.bucket,
           -- minutes of overlap between [ts, ts+10) and [bucket, bucket+15)
           (least(epoch(s.ts) + {snap_sec}, epoch(b.bucket) + {bucket_sec})
            - greatest(epoch(s.ts), epoch(b.bucket))) / 60 AS w
    FROM seg_snap s,
    LATERAL (SELECT DISTINCT unnest([
        time_bucket(INTERVAL {bucket_min} MINUTE, s.ts),
        time_bucket(INTERVAL {bucket_min} MINUTE, s.ts + INTERVAL ({snap_min} - 1) MINUTE)
    ]) AS bucket) b
"""


def build_day(day: date | str) -> dict:
    d = _day(day)
    cfg = load_config()
    snap_min = int(cfg["itic"]["snapshot_minutes"])
    jump = float(_cfg()["jump_kmh"])
    today = _events_file(d)
    if not today.exists():
        raise FileNotFoundError(f"ไม่พบ {rel(today)} (ต้อง validate ก่อน)")
    yesterday = _events_file(d - timedelta(days=1))
    # the previous day's last bucket is only needed to compare against today's 00:00 bucket
    files = [today.as_posix()] + ([yesterday.as_posix()] if yesterday.exists() else [])
    # yesterday's 23:45 bucket needs the 23:40 and 23:50 snapshots; start one bucket earlier
    # (23:30) so that last bucket is rebuilt exactly as it is in yesterday's own partition
    since = datetime.combine(d, datetime.min.time()) - timedelta(minutes=2 * BUCKET_MIN)

    con = connect()
    con.execute(
        "CREATE TEMP TABLE seg_snap AS "
        + _SEG_SNAP.format(files=files, since=since.isoformat(sep=" "))
    )
    con.execute(f"""
        CREATE TEMP TABLE seg15 AS
        WITH contrib AS ({
        _TO_BUCKETS.format(
            snap_sec=snap_min * 60,
            bucket_sec=BUCKET_MIN * 60,
            bucket_min=BUCKET_MIN,
            snap_min=snap_min,
        )
    })
        SELECT from_loc, to_loc, from_dir,
               bucket                                         AS ts,
               bucket + INTERVAL {BUCKET_MIN} MINUTE          AS available_time,
               any_value(adm2_pcode)                          AS adm2_pcode,
               (sum(speed * w) / sum(w))::REAL                AS speed,
               (sum(level_mean * w) / sum(w))::REAL           AS level_mean,
               count(*)::TINYINT                              AS n_snaps,
               sum(w)::TINYINT                                AS covered_min,
               sum(n_sublinks)::SMALLINT                      AS n_sublinks
        FROM contrib
        WHERE w > 0
        GROUP BY from_loc, to_loc, from_dir, bucket
    """)

    out_dir = path("silver") / "itic_seg15" / f"date={d.isoformat()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out, tmp = out_dir / "part.parquet", out_dir / "part.parquet.tmp"
    con.execute(f"""
        COPY (
            SELECT c.*,
                   p.speed                                                AS prev_speed,
                   coalesce(abs(c.speed - p.speed) > {jump}, FALSE)       AS flag_jump,
                   c.ts::DATE                                             AS date
            FROM seg15 c
            LEFT JOIN seg15 p
              ON p.from_loc = c.from_loc AND p.to_loc = c.to_loc AND p.from_dir = c.from_dir
             AND p.ts = c.ts - INTERVAL {BUCKET_MIN} MINUTE
            WHERE c.ts::DATE = DATE '{d.isoformat()}'
        ) TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    n_events, n_snapshots = con.execute(f"""
        SELECT count(*), count(DISTINCT snapshot_time)
        FROM read_parquet('{today.as_posix()}')
    """).fetchone()
    con.close()

    df = pl.read_parquet(tmp)
    try:
        contract().validate(df, lazy=True)
        contract_error = None
    except pa.errors.SchemaErrors as e:
        contract_error = str(e)[:4000]

    report = {
        "source": "itic_seg15",
        "date": d.isoformat(),
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "pass": contract_error is None,
        "contract_error": contract_error,
        "n_events": plain(n_events),
        "n_snapshots": plain(n_snapshots),
        "n_rows": df.height,
        "n_segments": df.select(pl.struct(SEGMENT).n_unique()).item(),
        "n_buckets": df["ts"].n_unique(),
        "n_flag_jump": int(df["flag_jump"].sum()),
        "share_two_snaps": round(float((df["n_snaps"] == 2).mean()), 4)
        if df.height
        else None,
        "mean_covered_min": round(float(df["covered_min"].cast(pl.Float64).mean()), 3)
        if df.height
        else None,
        "used_previous_day": yesterday.exists(),
        "file": rel(out),
    }
    del df
    write_json(
        path("silver") / "_quality" / "itic_seg15" / f"date={d.isoformat()}.json",
        report,
    )
    if not report["pass"]:
        tmp.unlink(missing_ok=True)
        raise TransformError(
            f"{d}: itic_seg15 ผิด contract (ดู _quality/itic_seg15/date={d}.json)"
        )
    os.replace(tmp, out)
    return report


# ---------------------------------------------------------------- step 2: all days
def build_segment_stats() -> dict:
    """Per-segment statistics and target-segment selection (decisions D3/D4 in config)."""
    cfg = load_config()
    t = _cfg()
    train_start, train_end = (date.fromisoformat(x) for x in cfg["split"]["train"])
    period_start = date.fromisoformat(cfg["period"]["start"])
    period_end = date.fromisoformat(cfg["period"]["end"])
    h0, h1 = (int(x) for x in t["eval_hours"])  # [h0, h1)
    n_train_days = (train_end - train_start).days + 1
    possible = n_train_days * (h1 - h0) * 60 // BUCKET_MIN
    snap_min = int(cfg["itic"]["snapshot_minutes"])
    seg15 = (path("silver") / "itic_seg15").as_posix() + "/date=*/part.parquet"
    events = (path("silver") / "itic_events").as_posix() + "/date=*/part.parquet"

    con = connect()
    con.execute(f"""
        CREATE TEMP TABLE stats AS
        WITH s AS (SELECT * FROM read_parquet('{seg15}')),
        tr AS (SELECT * FROM s WHERE ts >= TIMESTAMP '{train_start}' AND ts < TIMESTAMP '{train_end + timedelta(days=1)}'),
        a AS (
            SELECT {", ".join(SEGMENT)},
                   count(*)                                AS n_buckets_all,
                   min(ts)                                 AS first_ts,
                   max(ts)                                 AS last_ts,
                   mode(adm2_pcode)                        AS adm2_pcode,
                   count(DISTINCT adm2_pcode)              AS n_district_labels,
                   avg(flag_jump::INT)                     AS share_flag_jump
            FROM s GROUP BY ALL
        ),
        -- everything that can become a model feature is computed from the train window only
        b AS (
            SELECT {", ".join(SEGMENT)},
                   count(*)                                                  AS n_train_buckets,
                   count(*) FILTER (WHERE hour(ts) >= {h0} AND hour(ts) < {h1}) AS n_train_eval_buckets,
                   median(n_sublinks)                                        AS median_sublinks
            FROM tr GROUP BY ALL
        )
        SELECT a.*,
               b.median_sublinks,                                              -- train only (gold feature)
               coalesce(b.n_train_buckets, 0)                                  AS n_train_buckets,
               coalesce(b.n_train_eval_buckets, 0)                             AS n_train_eval_buckets,
               (coalesce(b.n_train_eval_buckets, 0) / {possible})::DOUBLE       AS completeness_train_eval,
               coalesce(b.n_train_eval_buckets, 0) >= {float(t["completeness_min"])} * {possible}
                 AND coalesce(b.n_train_buckets, 0) >= {int(t["min_train_buckets"])} AS is_target
        FROM a LEFT JOIN b USING ({", ".join(SEGMENT)})
        ORDER BY {", ".join(SEGMENT)}
    """)
    out = path("silver") / "itic_segment_stats.parquet"
    tmp = out.with_suffix(".tmp")
    con.execute(f"COPY stats TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    os.replace(tmp, out)

    cov = path("silver") / "itic_snapshot_coverage.parquet"
    cov_tmp = cov.with_suffix(".tmp")
    con.execute(f"""
        COPY (
            SELECT g.snapshot_time,
                   coalesce(e.n_segments, 0)        AS n_segments,
                   e.n_segments IS NOT NULL         AS is_present
            FROM (SELECT range AS snapshot_time FROM range(
                    TIMESTAMP '{period_start}', TIMESTAMP '{period_end + timedelta(days=1)}',
                    INTERVAL {snap_min} MINUTE)) g
            LEFT JOIN (
                SELECT snapshot_time, count(DISTINCT ({", ".join(SEGMENT)})) AS n_segments
                FROM read_parquet('{events}') GROUP BY 1
            ) e USING (snapshot_time)
            ORDER BY 1
        ) TO '{cov_tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    os.replace(cov_tmp, cov)

    summary = con.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE is_target),
               coalesce(sum(n_train_buckets), 0), coalesce(sum(n_train_buckets) FILTER (WHERE is_target), 0),
               (SELECT count(*) FILTER (WHERE NOT is_present) FROM read_parquet('{cov.as_posix()}')),
               (SELECT count(*) FROM read_parquet('{cov.as_posix()}'))
        FROM stats
    """).fetchone()
    con.close()
    n_seg, n_target, n_tr, n_tr_target, n_missing, n_expected = (
        plain(v) for v in summary
    )
    report = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rule": {
            "completeness_min": float(t["completeness_min"]),
            "eval_hours": [h0, h1],
            "min_train_buckets": int(t["min_train_buckets"]),
            "train": [train_start.isoformat(), train_end.isoformat()],
            "possible_train_eval_buckets": possible,
        },
        "n_segments": n_seg,
        "n_target_segments": n_target,
        "n_train_buckets": n_tr,
        "n_train_buckets_target": n_tr_target,
        "share_train_buckets_kept": round(n_tr_target / n_tr, 4) if n_tr else None,
        "n_snapshots_expected": n_expected,
        "n_snapshots_missing": n_missing,
        "files": [rel(out), rel(cov)],
    }
    write_json(path("silver") / "_quality" / "itic_segment_stats.json", report)
    return report


# ---------------------------------------------------------------- CLI
def _days(start: str, end: str) -> list[str]:
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]


def _print_stats(r: dict) -> None:
    print(
        f"segments: {r['n_target_segments']:,}/{r['n_segments']:,} เป็น target "
        f"(completeness ≥ {r['rule']['completeness_min']:.0%} ช่วง {r['rule']['eval_hours']} น.)  "
        f"เก็บข้อมูล train ไว้ {r['share_train_buckets_kept']:.1%}  "
        f"snapshot หาย {r['n_snapshots_missing']:,}/{r['n_snapshots_expected']:,}"
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--stats"]:
        _print_stats(build_segment_stats())
    elif len(args) in (1, 2):
        for d in _days(args[0], args[-1]):
            r = build_day(d)
            print(
                f"{d}  rows={r['n_rows']:,}  segments={r['n_segments']:,}  buckets={r['n_buckets']}  "
                f"jump={r['n_flag_jump']:,}  2-snaps={r['share_two_snaps']:.0%}"
            )
        if len(args) == 2:
            _print_stats(build_segment_stats())
    else:
        sys.exit(
            "usage: python -m bkk_traffic.transform.itic_15min YYYY-MM-DD [YYYY-MM-DD] | --stats"
        )
