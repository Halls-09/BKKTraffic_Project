"""Ingest one day of iTIC Historical Traffic: raw CSV -> checksum manifest -> bronze Parquet.

Bronze rule: keep every row and every column (no filtering), only fix types and the known
header bug, and add lineage columns. Cleaning happens later (validate / silver).

Run without Airflow:
    uv run python -m bkk_traffic.ingest.itic 2022-06-01            # one day
    uv run python -m bkk_traffic.ingest.itic 2022-06-01 2022-06-07 # inclusive range
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from bkk_traffic.config import load_config, path, project_root
from bkk_traffic.ingest import common
from bkk_traffic.ingest.common import RawFileChangedError, SchemaError, sha256

__all__ = [
    "RawFileChangedError",
    "SchemaError",
    "sha256",
]  # kept importable from here (tests use them)

_connect, _plain, _rel, _write_json = (
    common.connect,
    common.plain,
    common.rel,
    common.write_json,
)

SOURCE = "itic"


# ---------------------------------------------------------------- helpers
def _day(day: date | str) -> str:
    return (
        day.isoformat()
        if isinstance(day, date)
        else date.fromisoformat(day).isoformat()
    )


def find_raw_file(day: date | str) -> Path:
    """Raw files live in month folders (6-jun, 7-jul, ...) as itic_bkk_YYYY-MM-DD.csv."""
    d = _day(day)
    hits = sorted(path("raw_itic").glob(f"*/itic_bkk_{d}.csv"))
    if not hits:
        raise FileNotFoundError(f"ไม่พบไฟล์ iTIC ของวันที่ {d} ใน {path('raw_itic')}")
    if len(hits) > 1:
        raise FileExistsError(f"พบไฟล์ของวันที่ {d} มากกว่า 1 ไฟล์: {hits}")
    return hits[0]


def check_header(file: Path) -> None:
    expected = load_config()["itic"]["expected_columns"]
    with open(file, encoding="utf-8-sig") as f:
        header = f.readline().strip().split(",")
    if header != expected:
        raise SchemaError(
            f"{file.name}: header ไม่ตรงกับ config\n  ได้: {header}\n  ควรเป็น: {expected}"
        )


# ---------------------------------------------------------------- step 1: register raw
def register_raw(day: date | str) -> dict:
    """Checksum the raw file and record it in the manifest.

    The raw layer is read-only: if a manifest already exists and the checksum differs,
    someone replaced the raw file and we stop instead of silently re-ingesting new data.
    """
    d = _day(day)
    file = find_raw_file(d)
    check_header(file)
    digest = sha256(file)
    manifest_file = path("manifest") / SOURCE / f"date={d}.json"
    if manifest_file.exists():
        old = json.loads(manifest_file.read_text(encoding="utf-8"))
        if old["sha256"] != digest:
            raise RawFileChangedError(
                f"{file.name} เปลี่ยนไปจากตอน ingest ครั้งแรก ({old['sha256'][:12]} → {digest[:12]})"
            )
        return old
    entry = {
        "source": SOURCE,
        "date": d,
        "file": _rel(file),
        "bytes": file.stat().st_size,
        "sha256": digest,
        "registered_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    _write_json(manifest_file, entry)
    return entry


# ---------------------------------------------------------------- step 2: raw -> bronze
def to_bronze(day: date | str, manifest: dict | None = None) -> dict:
    """Write typed bronze Parquet for one day and return a profile of the raw rows.

    Output: data/bronze/itic/date=YYYY-MM-DD/part.parquet (overwritten atomically, so re-runs are safe)
            data/bronze/_profile/itic/date=YYYY-MM-DD.json
    """
    d = _day(day)
    manifest = manifest or register_raw(d)
    file = project_root() / manifest["file"]
    cfg = load_config()["itic"]

    # header says (event_time, event_id) but the values are (id, timestamp) -> read with swapped names
    names = list(cfg["expected_columns"])
    if cfg.get("swap_event_time_and_id", False):
        i, j = names.index("event_time"), names.index("event_id")
        names[i], names[j] = names[j], names[i]
    columns = ", ".join(f"'{n}': 'VARCHAR'" for n in names)

    out_dir = path("bronze") / SOURCE / f"date={d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file, tmp_file = out_dir / "part.parquet", out_dir / "part.parquet.tmp"

    con = _connect()
    con.execute(f"""
        CREATE TEMP TABLE bronze AS
        SELECT
            strptime(snapshot_time, '%Y-%m-%d %H:%M')             AS snapshot_time,
            event_id,
            try_strptime(event_time, '%Y-%m-%d %H:%M:%S')         AS event_time,
            try_cast(from_loc AS INTEGER)                         AS from_loc,
            try_cast(from_offset AS INTEGER)                      AS from_offset,
            from_dir,
            try_cast(to_loc AS INTEGER)                           AS to_loc,
            try_cast(to_offset AS INTEGER)                        AS to_offset,
            to_dir,
            event_code,
            quant_type,
            try_cast(quantity AS TINYINT)                         AS quantity,
            try_cast(link_speed AS SMALLINT)                      AS link_speed,
            adm2_pcode,
            adm2_name,
            description,
            DATE '{d}'                                            AS date,
            '{manifest["file"]}'                                  AS _source_file,
            '{manifest["sha256"]}'                                AS _source_sha256,
            now()::TIMESTAMP                                      AS _ingested_at
        FROM read_csv('{file.as_posix()}', header = true, columns = {{{columns}}})
    """)
    con.execute(
        f"COPY bronze TO '{tmp_file.as_posix()}' (FORMAT parquet, COMPRESSION zstd)"
    )
    os.replace(tmp_file, out_file)

    profile = (
        con.execute("""
        SELECT
            count(*)                                                     AS n_rows,
            count(DISTINCT snapshot_time)                                AS n_snapshots,
            min(snapshot_time)                                           AS first_snapshot,
            max(snapshot_time)                                           AS last_snapshot,
            count(DISTINCT (from_loc, to_loc, from_dir))                 AS n_segments,
            count(*) - count(DISTINCT (snapshot_time, from_loc, from_offset, from_dir, to_loc, to_offset, to_dir))
                                                                         AS n_exact_dup,
            count(*) - count(DISTINCT event_id)                          AS n_dup_event_id,
            count(*) FILTER (WHERE event_time IS NULL)                   AS n_bad_event_time,
            count(*) FILTER (WHERE event_time > snapshot_time)           AS n_event_after_snapshot,
            count(*) FILTER (WHERE link_speed IS NULL)                   AS n_null_speed,
            count(*) FILTER (WHERE link_speed < 0 OR link_speed > 150)   AS n_speed_out_of_range,
            count(*) FILTER (WHERE quantity NOT IN (1, 2, 3) OR quantity IS NULL) AS n_bad_quantity,
            count(*) FILTER (WHERE from_loc IS NULL OR to_loc IS NULL)   AS n_null_location,
            count(*) FILTER (WHERE adm2_pcode IS NULL)                   AS n_null_district,
            min(link_speed)                                              AS min_speed,
            max(link_speed)                                              AS max_speed
        FROM bronze
    """)
        .fetchdf()
        .iloc[0]
        .to_dict()
    )
    con.close()

    profile = {
        "source": SOURCE,
        "date": d,
        "bronze_file": _rel(out_file),
        "bronze_bytes": out_file.stat().st_size,
        "raw_sha256": manifest["sha256"],
        **{k: _plain(v) for k, v in profile.items()},
    }
    _write_json(path("bronze") / "_profile" / SOURCE / f"date={d}.json", profile)
    return profile


def ingest_day(day: date | str) -> dict:
    """register_raw + to_bronze in one call (what the CLI and tests use)."""
    return to_bronze(day, register_raw(day))


# ---------------------------------------------------------------- CLI
def _days(start: str, end: str) -> list[str]:
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python -m bkk_traffic.ingest.itic YYYY-MM-DD [YYYY-MM-DD]")
    for d in _days(sys.argv[1], sys.argv[-1]):
        p = ingest_day(d)
        print(
            f"{d}  rows={p['n_rows']:,}  snapshots={p['n_snapshots']}  bronze={p['bronze_bytes'] / 1e6:.1f} MB"
        )
