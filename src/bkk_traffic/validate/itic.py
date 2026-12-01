"""Validate one day of iTIC bronze -> clean events (silver) + quarantine + quality report.

Two levels of checks (proposal 4.2 "Data contract และ quality gate"):

1. Row rules (RULES below, SQL run in DuckDB): a row that breaks any rule is moved to
   data/quarantine/itic/ with the list of broken rules in `_reasons`. Nothing is deleted,
   so every removed row can be audited later. Exact duplicates (same position AND same
   reading) are handled here too: first copy kept, the rest quarantined as `duplicate_exact`.
   Rows at the same position with DIFFERENT readings are NOT duplicates (e.g. 32 vs 75 km/h at
   the same second, ~19k rows): both are kept, the segment median combines them later, and
   their count is recorded as a warning (`n_conflicting_position_rows`).

2. Partition gates (raise ValidationError, the DAG stops): row accounting must balance,
   lineage must match the manifest, the quarantined share must stay under the limit in
   config, and the clean output must satisfy the pandera contract in contract().

Things that are expected in this data and only *recorded* (not failed): missing snapshots
(only 44/122 days have all 144), events stamped a few minutes after their snapshot.

Output (atomic overwrite, safe to re-run):
    data/silver/itic_events/date=YYYY-MM-DD/part.parquet   clean rows
    data/quarantine/itic/date=YYYY-MM-DD/part.parquet      broken rows + _reasons (only if any)
    data/silver/_quality/itic/date=YYYY-MM-DD.json         counts per rule, gates, warnings

Run without Airflow:
    uv run python -m bkk_traffic.validate.itic 2022-06-01             # one day
    uv run python -m bkk_traffic.validate.itic 2022-06-01 2022-09-30  # range, then quality log
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandera.polars as pa
import polars as pl

from bkk_traffic.config import load_config, path
from bkk_traffic.ingest.common import connect, plain, rel, write_json

SOURCE = "itic"
POSITION_KEY = (
    "snapshot_time",
    "from_loc",
    "from_offset",
    "from_dir",
    "to_loc",
    "to_offset",
    "to_dir",
)
# a row is an exact duplicate when the position AND everything it reports are the same
READING = ("link_speed", "quantity", "adm2_pcode", "description")


class ValidationError(RuntimeError):
    """A partition-level gate failed: the day must not go to silver."""


# ---------------------------------------------------------------- row rules
def rules() -> dict[str, str]:
    """Rule name -> SQL condition that is TRUE when the row is BAD.

    Built from config so thresholds and expected constants live in configs/config.yaml.
    `districts` is the bronze reference table (join coverage at row level).
    """
    cfg = load_config()
    lo, hi = cfg["validate"]["itic"]["speed_range"]
    const = cfg["itic"]["expected_constants"]
    levels = cfg["itic"]["level_letters"]  # {L: 1, M: 2, H: 3}
    level_case = " ".join(f"WHEN '{k}' THEN {int(v)}" for k, v in levels.items())
    dirs = "('positive', 'negative')"
    return {
        "null_snapshot_time": "snapshot_time IS NULL",
        "snapshot_off_grid": f"minute(snapshot_time) % {int(cfg['itic']['snapshot_minutes'])} <> 0 "
        "OR second(snapshot_time) <> 0",
        "snapshot_wrong_day": "CAST(snapshot_time AS DATE) <> date",
        "null_event_time": "event_time IS NULL",
        "null_event_id": "event_id IS NULL",
        "duplicate_event_id": "_n_same_id > 1",
        "null_location": "from_loc IS NULL OR to_loc IS NULL",
        "bad_direction": f"from_dir IS NULL OR to_dir IS NULL OR from_dir NOT IN {dirs} OR to_dir NOT IN {dirs}",
        "bad_offset": "from_offset IS NULL OR to_offset IS NULL OR from_offset < 0 OR to_offset < 0",
        "bad_speed": f"link_speed IS NULL OR link_speed < {lo} OR link_speed > {hi}",
        "bad_quantity": "quantity IS NULL OR quantity NOT IN (1, 2, 3)",
        "unexpected_constant": f"event_code IS DISTINCT FROM '{const['event_code']}' "
        f"OR quant_type IS DISTINCT FROM '{const['quant_type']}'",
        "unknown_district": "_district_known IS NULL",
        "bad_description": "description IS NULL OR len(string_split(description, ',')) <> 4",
        "level_mismatch": f"(CASE split_part(description, ',', 2) {level_case} END) IS DISTINCT FROM quantity",
        "duplicate_exact": "_dup_rank > 1",
    }


# ---------------------------------------------------------------- output contract (pandera)
def contract() -> pa.DataFrameSchema:
    """What every clean silver event row is guaranteed to look like."""
    cfg = load_config()
    lo, hi = cfg["validate"]["itic"]["speed_range"]
    dirs = ["positive", "negative"]
    return pa.DataFrameSchema(
        {
            "snapshot_time": pa.Column(pl.Datetime("us"), nullable=False),
            "event_time": pa.Column(pl.Datetime("us"), nullable=False),
            "event_id": pa.Column(pl.Utf8, nullable=False, unique=True),
            "from_loc": pa.Column(pl.Int32, nullable=False),
            "from_offset": pa.Column(pl.Int32, pa.Check.ge(0), nullable=False),
            "from_dir": pa.Column(pl.Utf8, pa.Check.isin(dirs), nullable=False),
            "to_loc": pa.Column(pl.Int32, nullable=False),
            "to_offset": pa.Column(pl.Int32, pa.Check.ge(0), nullable=False),
            "to_dir": pa.Column(pl.Utf8, pa.Check.isin(dirs), nullable=False),
            "quantity": pa.Column(pl.Int8, pa.Check.isin([1, 2, 3]), nullable=False),
            "link_speed": pa.Column(
                pl.Int16, pa.Check.in_range(lo, hi), nullable=False
            ),
            "adm2_pcode": pa.Column(
                pl.Utf8, pa.Check.str_matches(r"^TH10\d{2}$"), nullable=False
            ),
            "adm2_name": pa.Column(pl.Utf8, nullable=True),
            "road_name": pa.Column(pl.Utf8, nullable=True),  # empty in ~1.4% of rows
            "from_name": pa.Column(pl.Utf8, nullable=True),
            "to_name": pa.Column(pl.Utf8, nullable=True),
            "date": pa.Column(pl.Date, nullable=False),
            "_source_file": pa.Column(pl.Utf8, nullable=False),
            "_source_sha256": pa.Column(pl.Utf8, nullable=False),
            "_validated_at": pa.Column(pl.Datetime("us"), nullable=False),
        },
        # same position may appear twice with different readings, never with the same one
        unique=[
            *POSITION_KEY,
            "link_speed",
            "quantity",
            "adm2_pcode",
            "road_name",
            "from_name",
            "to_name",
        ],
        strict=True,  # no unexpected columns
    )


CLEAN_SELECT = """
    snapshot_time, event_time, event_id,
    from_loc, from_offset, from_dir, to_loc, to_offset, to_dir,
    quantity, link_speed, adm2_pcode, adm2_name,
    nullif(trim(split_part(description, ',', 1)), '') AS road_name,
    nullif(trim(split_part(description, ',', 3)), '') AS from_name,
    nullif(trim(split_part(description, ',', 4)), '') AS to_name,
    date, _source_file, _source_sha256,
    now()::TIMESTAMP                                   AS _validated_at
"""


# ---------------------------------------------------------------- helpers
def _day(day: date | str) -> str:
    return (
        day.isoformat()
        if isinstance(day, date)
        else date.fromisoformat(day).isoformat()
    )


def _replace_or_remove(tmp: Path, target: Path, has_rows: bool) -> None:
    """Atomic publish; when there is nothing to write, remove a stale file from an older run."""
    if has_rows:
        os.replace(tmp, target)
    else:
        tmp.unlink(missing_ok=True)
        target.unlink(missing_ok=True)


# ---------------------------------------------------------------- validate one day
def validate_day(day: date | str) -> dict:
    d = _day(day)
    cfg = load_config()
    vcfg = cfg["validate"]["itic"]
    bronze_file = path("bronze") / SOURCE / f"date={d}" / "part.parquet"
    manifest_file = path("manifest") / SOURCE / f"date={d}.json"
    districts_file = path("bronze") / "reference" / "districts" / "part.parquet"
    for f in (bronze_file, manifest_file, districts_file):
        if not f.exists():
            raise FileNotFoundError(f"ไม่พบ {rel(f)} (ต้อง ingest ก่อน validate)")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    rule_sql = rules()
    # a rule that evaluates to NULL (comparison with a missing value) counts as broken
    flags = ", ".join(
        f'coalesce(({cond}), TRUE) AS "_r_{name}"' for name, cond in rule_sql.items()
    )
    bad_any = " OR ".join(f'"_r_{n}"' for n in rule_sql)
    reasons = ", ".join(f"CASE WHEN \"_r_{n}\" THEN '{n}' END" for n in rule_sql)

    con = connect()
    con.execute(f"""
        CREATE TEMP TABLE checked AS
        WITH b AS (
            SELECT bz.*,
                   d.adm2_pcode AS _district_known,
                   count(*) OVER (PARTITION BY event_id) AS _n_same_id,
                   row_number() OVER (PARTITION BY {", ".join(POSITION_KEY + READING)} ORDER BY event_id) AS _dup_rank
            FROM read_parquet('{bronze_file.as_posix()}') bz
            LEFT JOIN (SELECT DISTINCT adm2_pcode FROM read_parquet('{districts_file.as_posix()}')) d
                   USING (adm2_pcode)
        ), f AS (
            SELECT *, {flags} FROM b
        )
        SELECT *, ({bad_any}) AS _bad FROM f
    """)

    counts = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE _bad), "
        + ", ".join(f'count(*) FILTER (WHERE "_r_{n}")' for n in rule_sql)
        + " FROM checked"
    ).fetchone()
    n_bronze, n_bad, *per_rule = (plain(v) for v in counts)
    per_rule = dict(zip(rule_sql, per_rule, strict=True))

    # ---- write clean rows (tmp), quarantine rows (tmp)
    silver_dir = path("silver") / "itic_events" / f"date={d}"
    quar_dir = path("quarantine") / SOURCE / f"date={d}"
    silver_dir.mkdir(parents=True, exist_ok=True)
    quar_dir.mkdir(parents=True, exist_ok=True)
    silver_out, silver_tmp = (
        silver_dir / "part.parquet",
        silver_dir / "part.parquet.tmp",
    )
    quar_out, quar_tmp = quar_dir / "part.parquet", quar_dir / "part.parquet.tmp"

    con.execute(f"""
        COPY (SELECT {CLEAN_SELECT} FROM checked WHERE NOT _bad)
        TO '{silver_tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)
    bronze_cols = [
        r[0]
        for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{bronze_file.as_posix()}')"
        ).fetchall()
    ]
    con.execute(f"""
        COPY (
            SELECT {", ".join(bronze_cols)},
                   list_filter([{reasons}], lambda x: x IS NOT NULL) AS _reasons,
                   now()::TIMESTAMP AS _quarantined_at
            FROM checked WHERE _bad
        ) TO '{quar_tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)
    """)

    # ---- warnings: expected imperfections, recorded for the quality report
    snaps = con.execute("""
        SELECT count(DISTINCT snapshot_time) FILTER (WHERE NOT _bad),
               count(*) FILTER (WHERE NOT _bad AND event_time > snapshot_time),
               max(date_diff('second', snapshot_time, event_time)) FILTER (WHERE NOT _bad)
        FROM checked
    """).fetchone()
    per_day = 24 * 60 // int(cfg["itic"]["snapshot_minutes"])
    missing = [
        r[0].strftime("%H:%M")
        for r in con.execute(f"""
            SELECT g::TIMESTAMP FROM range(TIMESTAMP '{d}', TIMESTAMP '{d}' + INTERVAL 1 DAY,
                                          INTERVAL {int(cfg["itic"]["snapshot_minutes"])} MINUTE) t(g)
            ANTI JOIN (SELECT DISTINCT snapshot_time FROM checked WHERE NOT _bad) s ON s.snapshot_time = g
            ORDER BY 1
        """).fetchall()
    ]
    n_conflict = con.execute(f"""
        SELECT coalesce(sum(n), 0) FROM (
            SELECT count(*) AS n FROM checked WHERE NOT _bad
            GROUP BY {", ".join(POSITION_KEY)} HAVING count(*) > 1
        )
    """).fetchone()[0]
    sha_in_bronze = [
        r[0]
        for r in con.execute("SELECT DISTINCT _source_sha256 FROM checked").fetchall()
    ]
    con.close()

    # ---- gate: pandera contract on the clean output
    contract_error = None
    clean = pl.read_parquet(silver_tmp)
    n_clean = clean.height
    try:
        contract().validate(clean, lazy=True)
    except pa.errors.SchemaErrors as e:
        contract_error = str(e)[:4000]
    del clean

    share = n_bad / n_bronze if n_bronze else 1.0
    gates = {
        "non_empty": n_bronze > 0,
        "rows_balance": n_clean + n_bad == n_bronze,
        "lineage_matches_manifest": sha_in_bronze == [manifest["sha256"]],
        "quarantine_share_ok": share <= float(vcfg["max_quarantine_share"]),
        "contract_ok": contract_error is None,
    }
    report = {
        "source": SOURCE,
        "date": d,
        "validated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "pass": all(gates.values()),
        "gates": gates,
        "n_bronze": n_bronze,
        "n_clean": n_clean,
        "n_quarantined": n_bad,
        "quarantine_share": round(share, 6),
        "max_quarantine_share": float(vcfg["max_quarantine_share"]),
        "rule_counts": per_rule,
        "contract_error": contract_error,
        "warnings": {
            "n_snapshots": plain(snaps[0]),
            "n_snapshots_expected": per_day,
            "missing_snapshots": missing,
            "n_event_after_snapshot": plain(snaps[1]),
            "max_event_lag_seconds": plain(snaps[2]),
            "n_conflicting_position_rows": plain(n_conflict),
        },
        "silver_file": rel(silver_out),
        "quarantine_file": rel(quar_out) if n_bad else None,
    }
    write_json(path("silver") / "_quality" / SOURCE / f"date={d}.json", report)

    if not report["pass"]:
        silver_tmp.unlink(missing_ok=True)  # never publish a day that failed a gate
        quar_tmp.unlink(missing_ok=True)
        failed = [k for k, ok in gates.items() if not ok]
        raise ValidationError(
            f"{d}: gate ไม่ผ่าน {failed} (ดู data/silver/_quality/itic/date={d}.json)"
        )
    os.replace(silver_tmp, silver_out)
    _replace_or_remove(quar_tmp, quar_out, n_bad > 0)
    return report


# ---------------------------------------------------------------- quality log (all days)
def quality_log() -> pl.DataFrame:
    """One row per validated day (+ one column per rule), saved for the Data Quality Report (D2)."""
    files = sorted((path("silver") / "_quality" / SOURCE).glob("date=*.json"))
    if not files:
        raise FileNotFoundError("ยังไม่มีผล validate")
    rows = []
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append(
            {
                "date": date.fromisoformat(r["date"]),
                "pass": r["pass"],
                "n_bronze": r["n_bronze"],
                "n_clean": r["n_clean"],
                "n_quarantined": r["n_quarantined"],
                "quarantine_share": r["quarantine_share"],
                "n_snapshots": r["warnings"]["n_snapshots"],
                "n_missing_snapshots": len(r["warnings"]["missing_snapshots"]),
                "n_event_after_snapshot": r["warnings"]["n_event_after_snapshot"],
                "n_conflicting_position_rows": r["warnings"].get(
                    "n_conflicting_position_rows"
                ),
                **{f"rule_{k}": v for k, v in r["rule_counts"].items()},
            }
        )
    df = pl.DataFrame(rows)
    out = path("silver") / "_quality" / f"{SOURCE}_quality_log.parquet"
    tmp = out.with_suffix(".tmp")
    df.write_parquet(tmp)
    os.replace(tmp, out)
    return df


# ---------------------------------------------------------------- CLI
def _days(start: str, end: str) -> list[str]:
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python -m bkk_traffic.validate.itic YYYY-MM-DD [YYYY-MM-DD]")
    for d in _days(sys.argv[1], sys.argv[-1]):
        r = validate_day(d)
        broken = {k: v for k, v in r["rule_counts"].items() if v}
        print(
            f"{d}  clean={r['n_clean']:,}  quarantined={r['n_quarantined']:,}  "
            f"snapshots={r['warnings']['n_snapshots']}/{r['warnings']['n_snapshots_expected']}  {broken}"
        )
    if len(sys.argv) == 3:
        log = quality_log()
        print(
            f"\nquality log: {log.height} วัน  clean={log['n_clean'].sum():,}  "
            f"quarantined={log['n_quarantined'].sum():,}  ผ่าน {log['pass'].sum()}/{log.height}"
        )
