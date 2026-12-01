"""Tests for bkk_traffic.ingest.itic on a tiny synthetic project (no real data needed)."""

import json
from pathlib import Path

import duckdb
import pytest
import yaml

from bkk_traffic import config
from bkk_traffic.ingest import itic

HEADER = (
    "snapshot_time,event_time,event_id,from_loc,from_offset,from_dir,to_loc,to_offset,to_dir,"
    "event_code,quant_type,quantity,link_speed,adm2_pcode,adm2_name,description"
)
# note the iTIC bug: column 2 holds the id, column 3 holds the timestamp
ROWS = [
    '2022-06-01 00:00,I1,2022-05-31 23:59:52,100,10,positive,101,20,negative,A12,51,1,36,TH1032,Prawet,"Road A,L,X,Y"',
    '2022-06-01 00:00,I2,2022-05-31 23:59:52,100,30,positive,101,40,negative,A12,51,3,12,TH1032,Prawet,"Road A,H,X,Y"',
    '2022-06-01 00:10,I3,2022-06-01 00:09:55,100,10,positive,101,20,negative,A12,51,2,25,TH1032,Prawet,"Road A,M,X,Y"',
]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    real_cfg = yaml.safe_load(
        (Path(__file__).parents[1] / "configs" / "config.yaml").read_text(
            encoding="utf-8"
        )
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "config.yaml").write_text(
        yaml.safe_dump(real_cfg), encoding="utf-8"
    )
    raw = tmp_path / real_cfg["paths"]["raw_itic"] / "6-jun"
    raw.mkdir(parents=True)
    (raw / "itic_bkk_2022-06-01.csv").write_text(
        "﻿" + HEADER + "\n" + "\n".join(ROWS) + "\n", encoding="utf-8"
    )
    monkeypatch.setenv("BKK_PROJECT_ROOT", str(tmp_path))
    config.load_config.cache_clear()
    yield tmp_path
    config.load_config.cache_clear()


def test_ingest_day_writes_bronze_with_fixed_columns(project: Path) -> None:
    profile = itic.ingest_day("2022-06-01")
    assert profile["n_rows"] == 3
    assert profile["n_snapshots"] == 2

    df = duckdb.sql(
        f"SELECT * FROM '{(project / profile['bronze_file']).as_posix()}' ORDER BY event_id"
    ).df()
    assert df.event_id.tolist() == ["I1", "I2", "I3"]  # swapped back
    assert str(df.event_time.iloc[0]) == "2022-05-31 23:59:52"
    assert df.link_speed.tolist() == [36, 12, 25]
    assert set(df.columns) >= {"_source_file", "_source_sha256", "_ingested_at", "date"}


def test_profile_is_json_serializable(project: Path) -> None:
    """Airflow passes the profile between tasks as XCom (JSON); pandas/numpy types would fail there."""
    profile = itic.ingest_day("2022-06-01")
    assert json.loads(json.dumps(profile)) == profile
    assert profile["first_snapshot"] == "2022-06-01 00:00:00"


def test_rerun_is_idempotent(project: Path) -> None:
    first = itic.ingest_day("2022-06-01")
    second = itic.ingest_day("2022-06-01")
    assert first["n_rows"] == second["n_rows"]
    assert len(list((project / "data" / "bronze" / "itic").iterdir())) == 1


def test_changed_raw_file_is_rejected(project: Path) -> None:
    itic.ingest_day("2022-06-01")
    raw = itic.find_raw_file("2022-06-01")
    raw.write_text(raw.read_text(encoding="utf-8") + ROWS[0] + "\n", encoding="utf-8")
    with pytest.raises(itic.RawFileChangedError):
        itic.register_raw("2022-06-01")


def test_wrong_header_is_rejected(project: Path) -> None:
    raw = itic.find_raw_file("2022-06-01")
    raw.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(itic.SchemaError):
        itic.register_raw("2022-06-01")


def test_missing_day_raises(project: Path) -> None:
    with pytest.raises(FileNotFoundError):
        itic.find_raw_file("2022-06-02")


def test_manifest_records_checksum(project: Path) -> None:
    entry = itic.register_raw("2022-06-01")
    saved = json.loads(
        (
            project / "data" / "bronze" / "_manifest" / "itic" / "date=2022-06-01.json"
        ).read_text(encoding="utf-8")
    )
    assert (
        saved["sha256"]
        == entry["sha256"]
        == itic.sha256(itic.find_raw_file("2022-06-01"))
    )
