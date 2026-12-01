"""Ingest the small reference tables: raw CSV -> checksum manifest -> typed bronze Parquet.

Sources (see SOURCES below): iTIC Location Table (Bangkok subset + full TMC table EN/TH +
type lookups), Bangkok district polygons, Open-Meteo hourly weather, BOT holidays, the
team-built calendar and the team-built Traffy district statistics (train window only). Same bronze rules as iTIC: keep every row, only fix types, rename columns
to snake_case where the raw names contain spaces/symbols, and add lineage columns.

Extra gates for reference data (a bad lookup table silently breaks every join downstream):
  * header must match exactly                       -> SchemaError
  * a non-empty value that fails its type cast      -> SchemaError (never silently NULL)
  * the declared key must be unique                 -> SchemaError (would duplicate rows on join)
  * after all sources: join coverage vs iTIC bronze -> CoverageError (proposal 4.2 "Join coverage")

Run without Airflow:
    uv run python -m bkk_traffic.ingest.reference                  # all sources + coverage check
    uv run python -m bkk_traffic.ingest.reference weather tmc_bkk  # selected sources only
    uv run python -m bkk_traffic.ingest.reference --coverage       # coverage check only
"""

from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from bkk_traffic.config import load_config, path, project_root
from bkk_traffic.ingest.common import (
    RawFileChangedError,
    SchemaError,
    connect,
    plain,
    rel,
    sha256,
    write_json,
)

LAYER = "reference"


class CoverageError(RuntimeError):
    """Raised when reference tables do not cover the keys used by the iTIC data."""


# ---------------------------------------------------------------- source definitions
@dataclass(frozen=True)
class Col:
    raw: str  # column name in the raw CSV header
    name: str  # column name in bronze
    type: str = "VARCHAR"  # VARCHAR | INTEGER | DOUBLE | DATE | TIMESTAMP | BOOLEAN


@dataclass(frozen=True)
class Source:
    path_key: str  # key under `paths:` in config.yaml (a folder, or the file itself)
    file: (
        str | None
    )  # file name inside that folder; None if path_key points to the file
    columns: tuple[Col, ...]
    key: tuple[str, ...]  # bronze column(s) that must be unique
    note: str

    def raw_file(self) -> Path:
        p = path(self.path_key)
        return p / self.file if self.file else p


def _same(*names: str, type: str = "VARCHAR") -> tuple[Col, ...]:
    return tuple(Col(n, n, type) for n in names)


_TMC_COLUMNS = (
    Col("CC", "cc", "INTEGER"),
    Col("CID", "cid", "INTEGER"),
    Col("VERSION NR", "version_nr"),
    Col("TABLE", "table_nr", "INTEGER"),
    Col("LOCATION CODE", "loc_code", "INTEGER"),
    Col("(SUB)TYPE", "subtype"),  # e.g. P1.11 = cross-roads, L1.3 = 2nd class road
    Col("ROAD NUMBER", "road_number"),  # mostly numeric, but e.g. "CIE 8" exists
    Col("ROAD NAME", "road_name"),
    Col("JUNCTION NUMBER", "junction_number"),
    Col("FIRST NAME", "first_name"),
    Col("SECOND NAME", "second_name"),
    Col(
        "AREA REFERENCE", "area_ref", "INTEGER"
    ),  # parent administrative area (loc_code)
    Col("LINEAR REFERENCE", "linear_ref", "INTEGER"),  # road (class L) the point is on
    Col(
        "NEGATIVE OFFSET", "neg_offset", "INTEGER"
    ),  # previous point, negative direction
    Col("POSITIVE OFFSET", "pos_offset", "INTEGER"),  # next point, positive direction
    Col("INTERSECTION REFS", "intersection_refs"),
    Col("LATITUDE", "lat", "DOUBLE"),
    Col("LONGITUDE", "lon", "DOUBLE"),
    Col("URBAN", "urban", "INTEGER"),
    Col("INTERRUPT", "interrupt", "INTEGER"),
    Col("ISOLATED", "isolated", "INTEGER"),
    Col("IN+", "in_pos", "INTEGER"),
    Col("OUT+", "out_pos", "INTEGER"),
    Col("IN-", "in_neg", "INTEGER"),
    Col("OUT-", "out_neg", "INTEGER"),
    Col("PRESENT+", "present_pos", "INTEGER"),
    Col("PRESENT-", "present_neg", "INTEGER"),
)

SOURCES: dict[str, Source] = {
    "tmc_bkk": Source(
        "raw_location",
        "bkk_location_codes.csv",
        (
            Col("loc_code", "loc_code", "INTEGER"),
            *_same("adm2_pcode", "adm2_name"),
            *_same("lat", "lon", type="DOUBLE"),
            *_same("road_name", "first_name", "second_name"),
        ),
        key=("loc_code",),
        note="TMC points in Bangkok with district, WGS84 coordinates and road name",
    ),
    "tmc_en": Source(
        "raw_location",
        "location_table_en_TMC.csv",
        _TMC_COLUMNS,
        key=("loc_code",),
        note="Full Thailand TMC location table (ISO 14819), English names",
    ),
    "tmc_th": Source(
        "raw_location",
        "location_table_th_TMC.csv",
        _TMC_COLUMNS,
        key=("loc_code",),
        note="Full Thailand TMC location table (ISO 14819), Thai names",
    ),
    "tmc_types": Source(
        "raw_location",
        "location_table_ltef_TYPES.csv",
        (
            Col("CLASS", "class"),
            Col("TCD", "tcd", "INTEGER"),
            Col("TDESC", "tdesc"),
            Col("TNATCD", "tnatcd"),
            Col("TNATDESC", "tnatdesc"),
        ),
        key=("class", "tcd"),
        note="Lookup: TMC class + type code -> description",
    ),
    "tmc_subtypes": Source(
        "raw_location",
        "location_table_ltef_SUBTYPES.csv",
        (
            Col("CLASS", "class"),
            Col("TCD", "tcd", "INTEGER"),
            Col("STCD", "stcd", "INTEGER"),
            Col("SDESC", "sdesc"),
            Col("SNATCODE", "snatcode"),
            Col("SNATDESC", "snatdesc"),
        ),
        key=("class", "tcd", "stcd"),
        note="Lookup: TMC class + type + subtype code -> description (subtype 'P1.11' = P,1,11)",
    ),
    "districts": Source(
        "raw_districts",
        "bkk_districts_adm2.csv",
        (
            *_same("adm2_name", "adm2_name1", "adm2_name2", "adm2_name3", "adm2_pcode"),
            *_same("adm1_name", "adm1_name1", "adm1_name2", "adm1_name3", "adm1_pcode"),
            *_same("adm0_name", "adm0_name1", "adm0_name2", "adm0_name3", "adm0_pcode"),
            *_same("valid_on", "valid_to", type="DATE"),
            Col("area_sqkm", "area_sqkm", "DOUBLE"),
            *_same("version", "lang", "lang1", "lang2", "lang3", "adm2_ref_name"),
            *_same(
                "center_lat",
                "center_lon",
                "centroid_lat",
                "centroid_lon",
                type="DOUBLE",
            ),
            Col("geometry_wkt", "geometry_wkt"),  # WKT POLYGON, lon lat order
        ),
        key=("adm2_pcode",),
        note="50 Bangkok districts (OCHA adm2) with area and polygon",
    ),
    "weather": Source(
        "raw_weather",
        "openmeteo_hourly_2022-06_09.csv",
        (
            Col("point", "point"),
            *_same("latitude", "longitude", type="DOUBLE"),
            Col(
                "time", "time", "TIMESTAMP"
            ),  # local time, end of the hour (see config)
            Col("precipitation", "precipitation", "DOUBLE"),  # mm in the preceding hour
            Col("temperature_2m", "temperature_2m", "DOUBLE"),  # degrees C
        ),
        key=("point", "time"),
        note="Open-Meteo hourly precipitation and temperature at 3 points",
    ),
    "holidays_bot": Source(
        "raw_holidays",
        "holidays_th_2022.csv",
        (
            Col("date", "date", "DATE"),
            *_same("holiday_name", "weekday", "source"),
        ),
        key=("date",),
        note="Bank of Thailand financial-institution holidays 2022",
    ),
    "calendar_team": Source(
        "raw_calendar",
        None,
        (
            Col("date", "date", "DATE"),
            Col("dow", "dow", "INTEGER"),
            Col("day_name", "day_name"),
            *_same("is_weekend", "is_friday", type="BOOLEAN"),
            Col("holiday_name", "holiday_name"),
            *_same("is_holiday", "is_bank_holiday", "is_working_day", type="BOOLEAN"),
            Col("day_type", "day_type"),
            *_same(
                "is_gov_payday",
                "is_payday_25",
                "is_month_end_workday",
                "is_payday",
                "is_school_term",
                type="BOOLEAN",
            ),
        ),
        key=("date",),
        note="Team-built daily calendar: government holidays, paydays, school term",
    ),
    "traffy_district_static": Source(
        "raw_traffy_static",
        None,
        (
            Col("dcode", "dcode", "INTEGER"),  # 1001 -> adm2_pcode TH1001
            *_same("district", "district_en"),
            Col("area_sq_km", "area_sq_km", "DOUBLE"),
            Col("weather_point", "weather_point"),
            *_same(
                "train_total_reports",
                "train_traffic_reports",
                "train_flood_reports",
                "train_road_reports",
                type="INTEGER",
            ),
            *_same(
                "train_flood_per_day",
                "train_traffic_per_day",
                "train_flood_per_sq_km",
                "train_traffic_per_sq_km",
                type="DOUBLE",
            ),
            *_same("computed_from_split", "available_time"),
        ),
        key=("dcode",),
        note="Team-built Traffy Fondue report counts per district, computed from the train window only",
    ),
}


# ---------------------------------------------------------------- helpers
def _source(name: str) -> Source:
    if name not in SOURCES:
        raise KeyError(f"ไม่รู้จัก source '{name}' (มี: {', '.join(SOURCES)})")
    return SOURCES[name]


def _cast(col: Col) -> str:
    """SQL that casts the raw VARCHAR to the bronze type (NULL when the cast fails)."""
    q = f'"{col.raw}"'
    if col.type == "VARCHAR":
        return q
    if col.type == "INTEGER":
        # the TMC export writes integers as "10.0"; reject real fractions instead of rounding them
        d = f"try_cast({q} AS DOUBLE)"
        return f"CASE WHEN {d} = floor({d}) THEN CAST({d} AS INTEGER) END"
    return f"try_cast({q} AS {col.type})"


def check_header(name: str) -> None:
    src = _source(name)
    file = src.raw_file()
    with open(file, encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    expected = [c.raw for c in src.columns]
    if header != expected:
        raise SchemaError(
            f"{file.name}: header ไม่ตรงกับที่กำหนด\n  ได้: {header}\n  ควรเป็น: {expected}"
        )


# ---------------------------------------------------------------- step 1: register raw
def register_raw(name: str) -> dict:
    """Checksum the raw file and record it in the manifest (stop if it changed since first ingest)."""
    src = _source(name)
    file = src.raw_file()
    if not file.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ของ {name}: {file}")
    check_header(name)
    digest = sha256(file)
    manifest_file = path("manifest") / LAYER / f"{name}.json"
    if manifest_file.exists():
        old = json.loads(manifest_file.read_text(encoding="utf-8"))
        if old["sha256"] != digest:
            raise RawFileChangedError(
                f"{file.name} เปลี่ยนไปจากตอน ingest ครั้งแรก ({old['sha256'][:12]} → {digest[:12]})"
            )
        return old
    entry = {
        "source": name,
        "file": rel(file),
        "bytes": file.stat().st_size,
        "sha256": digest,
        "registered_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    write_json(manifest_file, entry)
    return entry


# ---------------------------------------------------------------- step 2: raw -> bronze
def to_bronze(name: str, manifest: dict | None = None) -> dict:
    """Write typed bronze Parquet for one reference source and return its profile.

    Output: data/bronze/reference/<name>/part.parquet  (atomic overwrite, safe to re-run)
            data/bronze/_profile/reference/<name>.json
    """
    src = _source(name)
    manifest = manifest or register_raw(name)
    file = project_root() / manifest["file"]
    raw_cols = ", ".join(f"'{c.raw}': 'VARCHAR'" for c in src.columns)
    select = ",\n            ".join(f'{_cast(c)} AS "{c.name}"' for c in src.columns)

    con = connect()
    con.execute(f"""
        CREATE TEMP TABLE raw AS
        SELECT * FROM read_csv('{file.as_posix()}', header = true, columns = {{{raw_cols}}})
    """)
    con.execute(f"""
        CREATE TEMP TABLE bronze AS
        SELECT
            {select},
            '{manifest["file"]}'      AS _source_file,
            '{manifest["sha256"]}'    AS _source_sha256,
            now()::TIMESTAMP          AS _ingested_at
        FROM raw
    """)

    # gate 1: no value may silently turn into NULL because of a bad cast
    typed = [c for c in src.columns if c.type != "VARCHAR"]
    fails = {}
    if typed:
        exprs = ", ".join(
            f'count(*) FILTER (WHERE "{c.raw}" IS NOT NULL AND trim("{c.raw}") <> \'\' '
            f"AND ({_cast(c)}) IS NULL)"
            for c in typed
        )
        counts = con.execute(f"SELECT {exprs} FROM raw").fetchone()
        fails = {c.name: n for c, n in zip(typed, counts, strict=True) if n}
    if fails:
        examples = {}
        for c in (c for c in typed if c.name in fails):
            rows = con.execute(
                f'SELECT DISTINCT "{c.raw}" FROM raw '
                f'WHERE "{c.raw}" IS NOT NULL AND ({_cast(c)}) IS NULL LIMIT 3'
            ).fetchall()
            examples[c.name] = [r[0] for r in rows]
        con.close()
        raise SchemaError(f"{name}: แปลง type ไม่ได้ {fails} ตัวอย่างค่า: {examples}")

    # gate 2: the key must be unique, or every join on it would duplicate rows
    key = ", ".join(f'"{k}"' for k in src.key)
    n_rows, n_keys, n_null_key = con.execute(f"""
        SELECT count(*), count(DISTINCT ({key})),
               count(*) FILTER (WHERE {" OR ".join(f'"{k}" IS NULL' for k in src.key)})
        FROM bronze
    """).fetchone()
    if n_keys != n_rows or n_null_key:
        con.close()
        raise SchemaError(
            f"{name}: key {src.key} ไม่ unique (แถว {n_rows:,}, key ไม่ซ้ำ {n_keys:,}, key ว่าง {n_null_key})"
        )

    out_dir = path("bronze") / LAYER / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file, tmp_file = out_dir / "part.parquet", out_dir / "part.parquet.tmp"
    con.execute(
        f"COPY bronze TO '{tmp_file.as_posix()}' (FORMAT parquet, COMPRESSION zstd)"
    )
    os.replace(tmp_file, out_file)

    nulls = con.execute(
        "SELECT "
        + ", ".join(f'count(*) - count("{c.name}")' for c in src.columns)
        + " FROM bronze"
    ).fetchone()
    con.close()

    profile = {
        "source": name,
        "note": src.note,
        "bronze_file": rel(out_file),
        "bronze_bytes": out_file.stat().st_size,
        "raw_sha256": manifest["sha256"],
        "n_rows": plain(n_rows),
        "n_columns": len(src.columns),
        "key": list(src.key),
        "null_counts": {
            c.name: plain(n) for c, n in zip(src.columns, nulls, strict=True)
        },
        "all_null_columns": [
            c.name for c, n in zip(src.columns, nulls, strict=True) if n == n_rows
        ],
    }
    write_json(path("bronze") / "_profile" / LAYER / f"{name}.json", profile)
    return profile


def ingest(name: str) -> dict:
    """register_raw + to_bronze for one source."""
    return to_bronze(name, register_raw(name))


# ---------------------------------------------------------------- step 3: join coverage
def _bronze(name: str) -> str:
    f = path("bronze") / LAYER / name / "part.parquet"
    if not f.exists():
        raise FileNotFoundError(f"ยังไม่มี bronze ของ {name} ({rel(f)}) ให้ ingest ก่อน")
    return f"read_parquet('{f.as_posix()}')"


def check_coverage() -> dict:
    """Proposal 4.2 "Join coverage": do the reference tables cover every key iTIC uses?

    Writes data/bronze/_profile/reference/coverage.json (always, so failures can be inspected)
    and raises CoverageError if any check fails.
    """
    cfg = load_config()
    max_unmatched = float(cfg["reference"]["coverage"]["max_unmatched_loc_share"])
    start = date.fromisoformat(cfg["period"]["start"])
    end = date.fromisoformat(cfg["period"]["end"])
    n_days = (end - start).days + 1
    itic = (path("bronze") / "itic").as_posix()
    if not any((path("bronze") / "itic").glob("date=*/part.parquet")):
        raise FileNotFoundError("ยังไม่มี bronze ของ iTIC ให้รัน ingest.itic ก่อน")
    itic = f"read_parquet('{itic}/date=*/part.parquet')"

    con = connect()
    con.execute(f"""
        CREATE TEMP TABLE locs AS
        SELECT DISTINCT loc FROM (SELECT from_loc AS loc FROM {itic} UNION ALL SELECT to_loc FROM {itic})
    """)
    loc = con.execute(f"""
        SELECT
            count(*)                                                     AS n_locs,
            count(*) FILTER (WHERE b.loc_code IS NOT NULL)               AS in_bkk,
            count(*) FILTER (WHERE e.loc_code IS NOT NULL)               AS in_tmc,
            count(*) FILTER (WHERE coalesce(b.lat, e.lat) IS NOT NULL)   AS with_coords
        FROM locs l
        LEFT JOIN {_bronze("tmc_bkk")} b ON b.loc_code = l.loc
        LEFT JOIN {_bronze("tmc_en")}  e ON e.loc_code = l.loc
    """).fetchone()
    unmatched = [
        r[0]
        for r in con.execute(f"""
        SELECT l.loc FROM locs l
        LEFT JOIN {_bronze("tmc_bkk")} b ON b.loc_code = l.loc
        LEFT JOIN {_bronze("tmc_en")}  e ON e.loc_code = l.loc
        WHERE coalesce(b.lat, e.lat) IS NULL ORDER BY 1
    """).fetchall()
    ]
    missing_districts = [
        r[0]
        for r in con.execute(f"""
        SELECT DISTINCT i.adm2_pcode FROM {itic} i
        ANTI JOIN {_bronze("districts")} d ON d.adm2_pcode = i.adm2_pcode ORDER BY 1
    """).fetchall()
    ]
    weather = con.execute(f"""
        SELECT point, count(*) AS n_hours,
               count(*) FILTER (WHERE precipitation IS NULL OR temperature_2m IS NULL) AS n_null
        FROM {_bronze("weather")}
        WHERE time >= TIMESTAMP '{start}' AND time < TIMESTAMP '{end + timedelta(days=1)}'
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    cal_missing = con.execute(f"""
        SELECT count(*) FROM range(DATE '{start}', DATE '{end + timedelta(days=1)}', INTERVAL 1 DAY) r(d)
        ANTI JOIN {_bronze("calendar_team")} c ON c.date = r.d::DATE
    """).fetchone()[0]
    hol_out = con.execute(f"""
        SELECT count(*) FROM {_bronze("holidays_bot")} WHERE year(date) <> {start.year}
    """).fetchone()[0]
    con.close()

    n_locs, in_bkk, in_tmc, with_coords = (plain(v) for v in loc)
    expected_hours = n_days * 24
    checks = {
        "loc_has_coordinates": {
            "pass": (n_locs - with_coords) / n_locs <= max_unmatched,
            "n_locs": n_locs,
            "in_tmc_bkk": in_bkk,
            "in_tmc_en": in_tmc,
            "with_coordinates": with_coords,
            "unmatched_share": round((n_locs - with_coords) / n_locs, 5),
            "max_unmatched_share": max_unmatched,
            "unmatched_locs": unmatched,
        },
        "district_in_reference": {
            "pass": not missing_districts,
            "missing_adm2_pcode": missing_districts,
        },
        "weather_every_hour": {
            "pass": bool(weather)
            and all(n == expected_hours and nn == 0 for _, n, nn in weather),
            "expected_hours_per_point": expected_hours,
            "points": {p: {"n_hours": n, "n_null": nn} for p, n, nn in weather},
        },
        "calendar_every_day": {
            "pass": cal_missing == 0,
            "n_missing_days": plain(cal_missing),
        },
        "holidays_in_study_year": {
            "pass": hol_out == 0,
            "n_outside_year": plain(hol_out),
        },
    }
    report = {
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "period": [start.isoformat(), end.isoformat()],
        "pass": all(c["pass"] for c in checks.values()),
        "checks": checks,
    }
    write_json(path("bronze") / "_profile" / LAYER / "coverage.json", report)
    if not report["pass"]:
        failed = [k for k, c in checks.items() if not c["pass"]]
        raise CoverageError(
            f"join coverage ไม่ผ่าน: {failed} (ดู data/bronze/_profile/reference/coverage.json)"
        )
    return report


def ingest_all() -> dict:
    """Ingest every source, then run the coverage check."""
    profiles = {name: ingest(name) for name in SOURCES}
    return {"profiles": profiles, "coverage": check_coverage()}


# ---------------------------------------------------------------- CLI
def _print_profile(p: dict) -> None:
    empty = (
        f"  all-null cols={len(p['all_null_columns'])}" if p["all_null_columns"] else ""
    )
    print(f"{p['source']:<14} rows={p['n_rows']:>7,}  cols={p['n_columns']:>2}{empty}")


def _print_coverage(r: dict) -> None:
    c = r["checks"]
    lc = c["loc_has_coordinates"]
    print(
        f"coverage: {'PASS' if r['pass'] else 'FAIL'}\n"
        f"  loc codes      {lc['with_coordinates']:,}/{lc['n_locs']:,} มีพิกัด "
        f"(bkk {lc['in_tmc_bkk']:,}, tmc {lc['in_tmc_en']:,}; ไม่พบ {len(lc['unmatched_locs'])})\n"
        f"  districts      ขาด {len(c['district_in_reference']['missing_adm2_pcode'])}\n"
        f"  weather        {c['weather_every_hour']['points']}\n"
        f"  calendar       ขาด {c['calendar_every_day']['n_missing_days']} วัน"
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--coverage"]:
        _print_coverage(check_coverage())
    elif args:
        for a in args:
            _print_profile(ingest(a))
    else:
        for a in SOURCES:
            _print_profile(ingest(a))
        _print_coverage(check_coverage())
