"""Tests for bkk_traffic.validate.itic on a tiny synthetic project (no real data needed)."""

import json
from pathlib import Path

import duckdb
import pytest
import yaml

from bkk_traffic import config
from bkk_traffic.ingest import itic
from bkk_traffic.validate import itic as v

HEADER = (
    "snapshot_time,event_time,event_id,from_loc,from_offset,from_dir,to_loc,to_offset,to_dir,"
    "event_code,quant_type,quantity,link_speed,adm2_pcode,adm2_name,description"
)


def row(
    i: int,
    snap: str = "00:00",
    offset: int = 10,
    quantity: int = 1,
    speed: int = 40,
    district: str = "TH1032",
    letter: str | None = None,
) -> str:
    """One raw iTIC line (note the iTIC header bug: col 2 = id, col 3 = time)."""
    letter = letter or {1: "L", 2: "M", 3: "H"}[quantity]
    return (
        f"2022-06-01 {snap},I{i:04d},2022-06-01 {snap}:00,100,{offset},positive,101,20,negative,"
        f'A12,51,{quantity},{speed},{district},Prawet,"Road A,{letter},From X,To Y"'
    )


CLEAN = [row(1), row(2, offset=30, quantity=3, speed=12), row(3, snap="00:10")]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = yaml.safe_load(
        (Path(__file__).parents[1] / "configs" / "config.yaml").read_text(
            encoding="utf-8"
        )
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "config.yaml").write_text(
        yaml.safe_dump(cfg), encoding="utf-8"
    )
    monkeypatch.setenv("BKK_PROJECT_ROOT", str(tmp_path))
    config.load_config.cache_clear()

    districts = tmp_path / "data/bronze/reference/districts"
    districts.mkdir(parents=True)
    duckdb.sql(
        f"COPY (SELECT 'TH1032' AS adm2_pcode) TO '{(districts / 'part.parquet').as_posix()}' (FORMAT parquet)"
    )

    def make_day(lines: list[str]) -> None:
        raw = tmp_path / cfg["paths"]["raw_itic"] / "6-jun" / "itic_bkk_2022-06-01.csv"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text("﻿" + HEADER + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
        # a fresh raw file means a fresh manifest (tests replace the file on purpose)
        (tmp_path / "data/bronze/_manifest/itic/date=2022-06-01.json").unlink(
            missing_ok=True
        )
        itic.ingest_day("2022-06-01")

    yield tmp_path, make_day
    config.load_config.cache_clear()


def relax_quarantine_gate(root: Path) -> None:
    """Tiny test days have few rows, so one bad row is far above the real 1% limit."""
    cfg_file = root / "configs/config.yaml"
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    cfg["validate"]["itic"]["max_quarantine_share"] = 1.0
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    config.load_config.cache_clear()


def read(project: Path, rel_path: str):
    return duckdb.sql(f"SELECT * FROM '{(project / rel_path).as_posix()}'")


def test_clean_day_goes_to_silver_with_parsed_description(project) -> None:
    root, make_day = project
    make_day(CLEAN)
    r = v.validate_day("2022-06-01")

    assert r["pass"] and r["n_clean"] == 3 and r["n_quarantined"] == 0
    assert r["quarantine_file"] is None
    df = read(root, r["silver_file"]).df()
    assert set(df.road_name) == {"Road A"} and set(df.to_name) == {"To Y"}
    assert "description" not in df.columns and "event_code" not in df.columns
    assert not (root / "data/quarantine/itic/date=2022-06-01/part.parquet").exists()
    # 2 of 144 snapshots present -> recorded as a warning, not a failure
    assert r["warnings"]["n_snapshots"] == 2
    assert len(r["warnings"]["missing_snapshots"]) == 142


def test_exact_duplicate_keeps_first_copy(project) -> None:
    root, make_day = project
    relax_quarantine_gate(root)
    make_day([*CLEAN, row(9)])  # same position, snapshot AND reading as I0001
    r = v.validate_day("2022-06-01")

    assert r["n_clean"] == 3 and r["rule_counts"]["duplicate_exact"] == 1
    q = read(root, r["quarantine_file"]).df()
    assert q.event_id.tolist() == ["I0009"]
    assert list(q._reasons.iloc[0]) == ["duplicate_exact"]


def test_conflicting_readings_at_same_position_are_both_kept(project) -> None:
    """Same position + second but 40 vs 75 km/h: two readings, not a duplicate (~19k in real data)."""
    root, make_day = project
    make_day([*CLEAN, row(9, speed=75)])
    r = v.validate_day("2022-06-01")

    assert r["n_clean"] == 4 and r["n_quarantined"] == 0
    assert r["warnings"]["n_conflicting_position_rows"] == 2
    speeds = read(root, r["silver_file"]).filter(
        "from_offset = 10 AND snapshot_time = '2022-06-01 00:00'"
    )
    assert sorted(x[0] for x in speeds.select("link_speed").fetchall()) == [40, 75]


def test_bad_rows_are_quarantined_with_every_reason(project) -> None:
    root, make_day = project
    relax_quarantine_gate(root)  # isolate row rules from the gate

    make_day(
        [
            *CLEAN,
            row(4, offset=40, speed=200),  # out of 0-150
            row(
                5, offset=50, quantity=1, letter="H"
            ),  # description says H, quantity says 1
            row(
                6, offset=60, district="TH9999", speed=999
            ),  # unknown district + bad speed
        ]
    )
    r = v.validate_day("2022-06-01")
    q = read(root, r["quarantine_file"]).df().set_index("event_id")

    assert r["n_clean"] == 3 and r["n_quarantined"] == 3
    assert list(q.loc["I0004", "_reasons"]) == ["bad_speed"]
    assert list(q.loc["I0005", "_reasons"]) == ["level_mismatch"]
    assert sorted(q.loc["I0006", "_reasons"]) == ["bad_speed", "unknown_district"]


def test_too_many_bad_rows_stops_the_day(project) -> None:
    root, make_day = project
    make_day([*CLEAN, row(4, offset=40, speed=200)])  # 1 of 4 rows = 25% > 1%
    with pytest.raises(v.ValidationError, match="quarantine_share_ok"):
        v.validate_day("2022-06-01")

    report = json.loads(
        (root / "data/silver/_quality/itic/date=2022-06-01.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["pass"] is False
    assert not (root / "data/silver/itic_events/date=2022-06-01/part.parquet").exists()
    assert not list((root / "data/silver/itic_events/date=2022-06-01").glob("*.tmp"))


def test_rerun_removes_stale_quarantine(project) -> None:
    root, make_day = project
    relax_quarantine_gate(root)
    make_day([*CLEAN, row(9)])
    v.validate_day("2022-06-01")
    assert (root / "data/quarantine/itic/date=2022-06-01/part.parquet").exists()

    make_day(CLEAN)  # source fixed
    r = v.validate_day("2022-06-01")
    assert r["n_quarantined"] == 0
    assert not (root / "data/quarantine/itic/date=2022-06-01/part.parquet").exists()


def test_lineage_must_match_manifest(project) -> None:
    root, make_day = project
    make_day(CLEAN)
    m = root / "data/bronze/_manifest/itic/date=2022-06-01.json"
    entry = json.loads(m.read_text(encoding="utf-8"))
    entry["sha256"] = "0" * 64
    m.write_text(json.dumps(entry), encoding="utf-8")
    with pytest.raises(v.ValidationError, match="lineage_matches_manifest"):
        v.validate_day("2022-06-01")


def test_contract_catches_what_a_missing_rule_lets_through(
    project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pandera contract is an independent safety net over the SQL rules."""
    root, make_day = project
    relax_quarantine_gate(root)  # so only the contract can stop the day
    make_day([*CLEAN, row(4, offset=40, speed=200)])
    without_speed_rule = {k: c for k, c in v.rules().items() if k != "bad_speed"}
    monkeypatch.setattr(v, "rules", lambda: without_speed_rule)
    with pytest.raises(v.ValidationError, match="contract_ok"):
        v.validate_day("2022-06-01")


def test_quality_log_has_one_row_per_day(project) -> None:
    root, make_day = project
    make_day(CLEAN)
    v.validate_day("2022-06-01")
    log = v.quality_log()
    assert log.height == 1 and log["n_clean"][0] == 3
    assert "rule_bad_speed" in log.columns
    assert (root / "data/silver/_quality/itic_quality_log.parquet").exists()


def test_missing_bronze_raises(project) -> None:
    with pytest.raises(FileNotFoundError):
        v.validate_day("2022-06-02")
