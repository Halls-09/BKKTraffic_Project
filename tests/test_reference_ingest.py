"""Tests for bkk_traffic.ingest.reference on a tiny synthetic project (no real data needed)."""

import csv
import json
from pathlib import Path

import duckdb
import pytest
import yaml

from bkk_traffic import config
from bkk_traffic.ingest import reference as ref

# default raw value per bronze type (written the way the real exports write them)
DEFAULTS = {
    "VARCHAR": "x",
    "INTEGER": "1.0",  # TMC export writes integers as floats
    "DOUBLE": "1.5",
    "DATE": "2022-06-01",
    "TIMESTAMP": "2022-06-01T00:00",
    "BOOLEAN": "False",
}

# rows per source, given as {raw column: value}; unspecified columns get DEFAULTS
ROWS: dict[str, list[dict]] = {
    "tmc_bkk": [
        {"loc_code": "100", "lat": "13.7", "lon": "100.5"},
        {"loc_code": "101", "lat": "13.8", "lon": "100.6"},
    ],
    "tmc_en": [
        {"LOCATION CODE": "100.0", "LATITUDE": "13.7"},
        {"LOCATION CODE": "101.0", "LATITUDE": "13.8"},
        {
            "LOCATION CODE": "102.0",
            "LATITUDE": "",
        },  # area/road codes have no coordinates
    ],
    "tmc_th": [{"LOCATION CODE": "100.0"}],
    "tmc_types": [{"CLASS": "P", "TCD": "1"}, {"CLASS": "L", "TCD": "1"}],
    "tmc_subtypes": [{"CLASS": "P", "TCD": "1", "STCD": "11"}],
    "districts": [
        {"adm2_pcode": "TH1032", "geometry_wkt": "POLYGON ((0 0, 1 0, 1 1, 0 0))"}
    ],
    "weather": [
        {"point": "central", "time": f"2022-06-01T{h:02d}:00", "precipitation": "0.0"}
        for h in range(24)
    ],
    "holidays_bot": [{"date": "2022-06-03"}],
    "calendar_team": [{"date": "2022-06-01", "is_weekend": "False"}],
    "traffy_district_static": [{"dcode": "1032"}],
}


def write_source(name: str, rows: list[dict]) -> Path:
    src = ref.SOURCES[name]
    file = src.raw_file()
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(
        file, "w", encoding="utf-8-sig", newline=""
    ) as f:  # real files have a BOM
        w = csv.writer(f)
        w.writerow([c.raw for c in src.columns])
        for r in rows:
            w.writerow([r.get(c.raw, DEFAULTS[c.type]) for c in src.columns])
    return file


def write_itic_bronze(project: Path, locs: list[tuple[int, int]]) -> None:
    out = project / "data" / "bronze" / "itic" / "date=2022-06-01"
    out.mkdir(parents=True, exist_ok=True)
    values = ", ".join(f"({a}, {b}, 'TH1032')" for a, b in locs)
    duckdb.sql(
        f"COPY (SELECT * FROM (VALUES {values}) t(from_loc, to_loc, adm2_pcode)) "
        f"TO '{(out / 'part.parquet').as_posix()}' (FORMAT parquet)"
    )


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg = yaml.safe_load(
        (Path(__file__).parents[1] / "configs" / "config.yaml").read_text(
            encoding="utf-8"
        )
    )
    cfg["period"] = {
        "start": "2022-06-01",
        "end": "2022-06-01",
    }  # 1 day -> 24 weather hours
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "config.yaml").write_text(
        yaml.safe_dump(cfg), encoding="utf-8"
    )
    monkeypatch.setenv("BKK_PROJECT_ROOT", str(tmp_path))
    config.load_config.cache_clear()
    for name, rows in ROWS.items():
        write_source(name, rows)
    write_itic_bronze(tmp_path, [(100, 101)])
    yield tmp_path
    config.load_config.cache_clear()


def bronze(project: Path, name: str):
    return duckdb.sql(
        f"SELECT * FROM '{(project / 'data/bronze/reference' / name / 'part.parquet').as_posix()}'"
    )


def test_ingest_all_writes_typed_bronze_and_passes_coverage(project: Path) -> None:
    out = ref.ingest_all()
    assert out["coverage"]["pass"]
    assert out["profiles"]["tmc_en"]["n_rows"] == 3

    tmc = bronze(project, "tmc_en")
    types = dict(zip(tmc.columns, tmc.types, strict=True))
    assert str(types["loc_code"]) == "INTEGER" and str(types["lat"]) == "DOUBLE"
    assert sorted(r[0] for r in tmc.select("loc_code").fetchall()) == [100, 101, 102]

    w = bronze(project, "weather")
    assert str(dict(zip(w.columns, w.types, strict=True))["time"]) == "TIMESTAMP"
    assert {"_source_file", "_source_sha256", "_ingested_at"} <= set(w.columns)


def test_profile_is_json_serializable(project: Path) -> None:
    """Airflow passes the profile between tasks as XCom (JSON)."""
    write_source("districts", [{"adm2_pcode": "TH1032", "adm2_name2": ""}])
    profile = ref.ingest("districts")
    assert json.loads(json.dumps(profile)) == profile
    assert profile["null_counts"]["adm2_name2"] == 1
    assert "adm2_name2" in profile["all_null_columns"]


def test_rerun_is_idempotent(project: Path) -> None:
    first = ref.ingest("tmc_bkk")
    second = ref.ingest("tmc_bkk")
    assert first["n_rows"] == second["n_rows"] == 2
    assert [p.name for p in (project / "data/bronze/reference/tmc_bkk").iterdir()] == [
        "part.parquet"
    ]


@pytest.mark.parametrize("bad", ["abc", "10.5"])
def test_bad_cast_is_rejected_not_nulled(project: Path, bad: str) -> None:
    """'abc' and a real fraction must stop the run instead of becoming NULL / being rounded."""
    write_source("tmc_en", [{"LOCATION CODE": "100.0", "AREA REFERENCE": bad}])
    with pytest.raises(ref.SchemaError, match="area_ref"):
        ref.ingest("tmc_en")


def test_duplicate_key_is_rejected(project: Path) -> None:
    write_source("tmc_bkk", [{"loc_code": "100"}, {"loc_code": "100"}])
    with pytest.raises(ref.SchemaError, match="unique"):
        ref.ingest("tmc_bkk")


def test_wrong_header_is_rejected(project: Path) -> None:
    ref.SOURCES["holidays_bot"].raw_file().write_text(
        "date,name\n2022-06-03,x\n", encoding="utf-8"
    )
    with pytest.raises(ref.SchemaError, match="header"):
        ref.register_raw("holidays_bot")


def test_changed_raw_file_is_rejected(project: Path) -> None:
    ref.ingest("holidays_bot")
    write_source("holidays_bot", [{"date": "2022-06-03"}, {"date": "2022-07-13"}])
    with pytest.raises(ref.RawFileChangedError):
        ref.register_raw("holidays_bot")


def test_coverage_fails_on_missing_weather_hour(project: Path) -> None:
    write_source("weather", ROWS["weather"][:-1])  # 23 of 24 hours
    with pytest.raises(ref.CoverageError, match="weather_every_hour"):
        ref.ingest_all()
    report = json.loads(
        (project / "data/bronze/_profile/reference/coverage.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["pass"] is False  # report is written even when the check fails


def test_coverage_fails_when_too_many_locs_unmatched(project: Path) -> None:
    write_itic_bronze(
        project, [(100, 101), (102, 999)]
    )  # 102 has no coords, 999 unknown
    with pytest.raises(ref.CoverageError, match="loc_has_coordinates"):
        ref.ingest_all()
    report = json.loads(
        (project / "data/bronze/_profile/reference/coverage.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["checks"]["loc_has_coordinates"]["unmatched_locs"] == [102, 999]


def test_unknown_source_raises(project: Path) -> None:
    with pytest.raises(KeyError):
        ref.ingest("nope")
