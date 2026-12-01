"""Tests for bkk_traffic.transform.itic_15min on tiny synthetic silver events."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest
import yaml

from bkk_traffic import config
from bkk_traffic.transform import itic_15min as t


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = yaml.safe_load(
        (Path(__file__).parents[1] / "configs" / "config.yaml").read_text(
            encoding="utf-8"
        )
    )
    cfg["period"] = {"start": "2022-06-01", "end": "2022-06-02"}
    cfg["split"]["train"] = ["2022-06-01", "2022-06-01"]
    cfg["transform"]["itic"].update(
        {"eval_hours": [0, 24], "completeness_min": 0.5, "min_train_buckets": 1}
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "config.yaml").write_text(
        yaml.safe_dump(cfg), encoding="utf-8"
    )
    monkeypatch.setenv("BKK_PROJECT_ROOT", str(tmp_path))
    config.load_config.cache_clear()

    def events(day: str, rows: list[tuple]) -> None:
        """rows: (from_loc, to_loc, from_dir, 'HH:MM', speed[, quantity])"""
        out = tmp_path / "data/silver/itic_events" / f"date={day}"
        out.mkdir(parents=True, exist_ok=True)
        values = ", ".join(
            f"({a}, {b}, '{d}', TIMESTAMP '{day} {hm}', {s}, {r[5] if len(r) > 5 else 1})"
            for r in rows
            for a, b, d, hm, s in [r[:5]]
        )
        duckdb.sql(f"""
            COPY (
                SELECT from_loc::INTEGER AS from_loc, to_loc::INTEGER AS to_loc, from_dir,
                       snapshot_time, link_speed::SMALLINT AS link_speed, quantity::TINYINT AS quantity,
                       'TH1032' AS adm2_pcode
                FROM (VALUES {values}) v(from_loc, to_loc, from_dir, snapshot_time, link_speed, quantity)
            ) TO '{(out / "part.parquet").as_posix()}' (FORMAT parquet)
        """)

    yield tmp_path, events
    config.load_config.cache_clear()


def buckets(root: Path, day: str) -> dict:
    df = duckdb.sql(
        f"SELECT * FROM '{(root / 'data/silver/itic_seg15' / f'date={day}' / 'part.parquet').as_posix()}'"
        " ORDER BY from_dir, ts"
    ).df()
    return {(r.from_dir, r.ts.strftime("%H:%M")): r for r in df.itertuples()}


def test_buckets_are_overlap_weighted(project) -> None:
    root, events = project
    events("2022-06-01", [(1, 2, "positive", "00:00", 30), (1, 2, "positive", "00:10", 60),
                          (1, 2, "positive", "00:20", 90)])  # fmt: skip
    t.build_day("2022-06-01")
    b = buckets(root, "2022-06-01")

    b00, b15 = b[("positive", "00:00")], b[("positive", "00:15")]
    assert b00.speed == pytest.approx((30 * 10 + 60 * 5) / 15)  # :00 x10 + :10 x5
    assert b15.speed == pytest.approx((60 * 5 + 90 * 10) / 15)  # :10 x5 + :20 x10
    assert (b00.n_snaps, b00.covered_min) == (2, 15)
    assert b00.available_time == b00.ts + pd.Timedelta(minutes=15)


def test_no_future_snapshot_leaks_into_a_bucket(project) -> None:
    """The :20 snapshot starts after bucket :00 ends, so it must not change it."""
    root, events = project
    events("2022-06-01", [(1, 2, "positive", "00:00", 30), (1, 2, "positive", "00:10", 60),
                          (1, 2, "positive", "00:20", 150)])  # fmt: skip
    t.build_day("2022-06-01")
    assert buckets(root, "2022-06-01")[("positive", "00:00")].speed == pytest.approx(40)


def test_sublinks_are_combined_with_median(project) -> None:
    root, events = project
    events("2022-06-01", [(1, 2, "positive", "00:00", s) for s in (10, 20, 90)])
    t.build_day("2022-06-01")
    b = buckets(root, "2022-06-01")[("positive", "00:00")]
    assert b.speed == pytest.approx(20) and b.n_sublinks == 3


def test_missing_snapshot_gives_partial_coverage(project) -> None:
    root, events = project
    events(
        "2022-06-01", [(1, 2, "positive", "00:10", 50)]
    )  # only :10 -> 5 min of :00 and :15
    t.build_day("2022-06-01")
    b = buckets(root, "2022-06-01")
    assert (b[("positive", "00:00")].n_snaps, b[("positive", "00:00")].covered_min) == (
        1,
        5,
    )
    assert (b[("positive", "00:15")].n_snaps, b[("positive", "00:15")].covered_min) == (
        1,
        5,
    )
    assert (
        "positive",
        "00:30",
    ) not in b  # no data -> no row (the grid is built in gold)


def test_directions_are_separate_segments(project) -> None:
    root, events = project
    events(
        "2022-06-01", [(1, 2, "positive", "00:00", 80), (1, 2, "negative", "00:00", 10)]
    )
    t.build_day("2022-06-01")
    b = buckets(root, "2022-06-01")
    assert b[("positive", "00:00")].speed == 80 and b[("negative", "00:00")].speed == 10


def test_jump_flag_compares_across_midnight(project) -> None:
    root, events = project
    events(
        "2022-06-01",
        [(1, 2, "positive", "23:40", 100), (1, 2, "positive", "23:50", 100)],
    )
    events(
        "2022-06-02", [(1, 2, "positive", "00:00", 20), (1, 2, "positive", "00:10", 20)]
    )
    r = t.build_day("2022-06-02")
    b = buckets(root, "2022-06-02")[("positive", "00:00")]
    assert r["used_previous_day"]
    assert b.prev_speed == pytest.approx(100) and bool(b.flag_jump)  # |20 - 100| > 60


def test_first_day_has_no_previous_bucket(project) -> None:
    root, events = project
    events("2022-06-02", [(1, 2, "positive", "00:00", 20)])
    r = t.build_day("2022-06-02")
    b = buckets(root, "2022-06-02")[("positive", "00:00")]
    assert not r["used_previous_day"] and not bool(b.flag_jump)


def test_segment_stats_select_targets_and_record_missing_snapshots(project) -> None:
    root, events = project
    full = [
        (1, 2, "positive", f"{h:02d}:{m:02d}", 40)
        for h in range(24)
        for m in range(0, 60, 10)
    ]
    events(
        "2022-06-01", [*full, (3, 4, "positive", "08:00", 40)]
    )  # seg 3->4: 2 of 96 buckets
    events("2022-06-02", [(1, 2, "positive", "00:00", 40)])
    t.build_day("2022-06-01")
    t.build_day("2022-06-02")
    r = t.build_segment_stats()

    stats = (
        duckdb.sql(
            f"SELECT * FROM '{(root / 'data/silver/itic_segment_stats.parquet').as_posix()}'"
        )
        .df()
        .set_index("from_loc")
    )
    assert (
        bool(stats.loc[1, "is_target"])
        and stats.loc[1, "completeness_train_eval"] == 1.0
    )
    assert not bool(stats.loc[3, "is_target"])
    assert r["n_target_segments"] == 1 and r["n_segments"] == 2
    # 2 days x 144 snapshots expected; day 1 complete, day 2 has a single snapshot
    assert r["n_snapshots_expected"] == 288 and r["n_snapshots_missing"] == 143


def test_missing_events_raises(project) -> None:
    with pytest.raises(FileNotFoundError):
        t.build_day("2022-06-01")


def test_median_sublinks_uses_train_window_only(project) -> None:
    """median_sublinks becomes a gold feature, so data outside train must not change it."""
    root, events = project
    train_day = [
        (1, 2, "positive", f"{h:02d}:00", 40) for h in range(24)
    ]  # 1 sub-link per snapshot
    events("2022-06-01", train_day)
    events(
        "2022-06-02",
        [(1, 2, "positive", f"{h:02d}:00", 40) for h in range(24) for _ in range(9)],
    )
    t.build_day("2022-06-01")
    t.build_day("2022-06-02")
    t.build_segment_stats()
    stats = duckdb.sql(
        f"SELECT median_sublinks FROM '{(root / 'data/silver/itic_segment_stats.parquet').as_posix()}'"
    ).fetchall()
    assert stats == [
        (1.0,)
    ]  # day 2 (not train) has 9 sub-links per snapshot and is ignored
