"""Leakage and correctness tests for bkk_traffic.features.gold (proposal 6.2 "as-of cutoff tests").

Synthetic world: 6 days, 1 target segment A (1->2) with a downstream neighbour B (2->3).
Split: train 06-01..06-04, val 06-05, test 06-06.
"""

from pathlib import Path

import duckdb
import pandas as pd
import pytest
import yaml

from bkk_traffic import config
from bkk_traffic.features import gold

DAYS = [f"2022-06-0{i}" for i in range(1, 7)]
A = (1, 2, "positive")
B = (2, 3, "positive")


def _write(sql: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    duckdb.sql(f"COPY ({sql}) TO '{out.as_posix()}' (FORMAT parquet)")


def write_seg15(
    root: Path, day: str, speed_sql: str = "40 + slot % 20", where: str = "TRUE"
) -> None:
    """Every bucket of the day for A and B; speed is an SQL expression of `slot` and `seg`."""
    _write(
        f"""
        SELECT from_loc::INTEGER AS from_loc, to_loc::INTEGER AS to_loc, from_dir, ts,
               ts + INTERVAL 15 MINUTE AS available_time, 'TH1032' AS adm2_pcode,
               ({speed_sql})::REAL AS speed, 1.0::REAL AS level_mean, 2::TINYINT AS n_snaps,
               15::TINYINT AS covered_min, 1::SMALLINT AS n_sublinks, NULL::REAL AS prev_speed,
               FALSE AS flag_jump, ts::DATE AS date
        FROM (
            SELECT s.*, r.range AS ts, (hour(r.range) * 60 + minute(r.range)) // 15 AS slot
            FROM (VALUES {A}, {B}) s(from_loc, to_loc, from_dir),
                 range(TIMESTAMP '{day}', TIMESTAMP '{day}' + INTERVAL 1 DAY, INTERVAL 15 MINUTE) r
        ) x, (SELECT 1) seg
        WHERE {where}
        """,
        root / "data/silver/itic_seg15" / f"date={day}" / "part.parquet",
    )


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg = yaml.safe_load(
        (Path(__file__).parents[1] / "configs" / "config.yaml").read_text(
            encoding="utf-8"
        )
    )
    cfg["period"] = {"start": DAYS[0], "end": DAYS[-1]}
    cfg["split"] = {
        "train": [DAYS[0], DAYS[3]],
        "val": [DAYS[4], DAYS[4]],
        "test": [DAYS[5], DAYS[5]],
    }
    cfg["transform"]["itic"]["min_train_buckets"] = 1
    cfg["gold"]["hist_min_n"] = 1
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "config.yaml").write_text(
        yaml.safe_dump(cfg), encoding="utf-8"
    )
    monkeypatch.setenv("BKK_PROJECT_ROOT", str(tmp_path))
    config.load_config.cache_clear()

    for d in DAYS:
        write_seg15(tmp_path, d)
    _write(
        f"""SELECT * FROM (VALUES
              ({A[0]}, {A[1]}, '{A[2]}', 'Road A', TRUE),
              ({B[0]}, {B[1]}, '{B[2]}', 'Road A', FALSE)) v(from_loc, to_loc, from_dir, road_name, is_target),
            (SELECT 'TH1032' AS adm2_pcode, 'central' AS weather_point, 500.0::REAL AS length_m,
                    FALSE AS is_self_loop, '2nd class road' AS road_class, 'cross-roads' AS from_point_type,
                    'cross-roads' AS to_point_type, 1.0 AS median_sublinks, 1.0 AS completeness_train_eval)""",
        tmp_path / "data/silver/itic_segments.parquet",
    )
    _write(
        f"SELECT {A[0]} AS from_loc, {A[1]} AS to_loc, '{A[2]}' AS from_dir, "
        f"{B[0]} AS nb_from_loc, {B[1]} AS nb_to_loc, '{B[2]}' AS nb_from_dir, 'down1' AS relation",
        tmp_path / "data/silver/itic_segment_graph.parquet",
    )
    ref = tmp_path / "data/bronze/reference"
    _write(
        f"""SELECT d::DATE AS date, isodow(d) < 6 AS is_working_day, isodow(d) >= 6 AS is_weekend,
                   isodow(d) = 5 AS is_friday, FALSE AS is_holiday, FALSE AS is_bank_holiday,
                   FALSE AS is_payday, FALSE AS is_gov_payday, FALSE AS is_payday_25,
                   FALSE AS is_month_end_workday, TRUE AS is_school_term,
                   CASE WHEN isodow(d) < 6 THEN 'workday' ELSE 'weekend' END AS day_type
            FROM range(DATE '{DAYS[0]}', DATE '{DAYS[-1]}' + 2, INTERVAL 1 DAY) r(d)""",
        ref / "calendar_team/part.parquet",
    )
    _write(
        "SELECT 'TH1032' AS adm2_pcode, 10.0 AS area_sqkm",
        ref / "districts/part.parquet",
    )
    _write(
        "SELECT 1032 AS dcode, 1.0 AS train_flood_per_day, 2.0 AS train_traffic_per_day, "
        "3.0 AS train_flood_per_sq_km, 4.0 AS train_traffic_per_sq_km",
        ref / "traffy_district_static/part.parquet",
    )
    write_weather(tmp_path)
    yield tmp_path
    config.load_config.cache_clear()


def write_weather(root: Path, spike_at: str | None = None) -> None:
    spike = (
        f"CASE WHEN t = TIMESTAMP '{spike_at}' THEN 99.0 ELSE 1.0 END"
        if spike_at
        else "1.0"
    )
    _write(
        f"""SELECT 'central' AS point, t AS time, {spike} AS precipitation, 30.0 AS temperature_2m
            FROM range(TIMESTAMP '{DAYS[0]}', TIMESTAMP '{DAYS[-1]}' + INTERVAL 2 DAY, INTERVAL 1 HOUR) r(t)""",
        root / "data/bronze/reference/weather/part.parquet",
    )


def rows(root: Path, day: str):
    return duckdb.sql(
        f"SELECT * FROM '{(root / 'data/gold/itic_features' / f'date={day}' / 'part.parquet').as_posix()}'"
        " ORDER BY ts"
    ).df()


FEATURES = [c for cols in gold.FEATURE_GROUPS.values() for c in cols]


def test_future_data_does_not_change_any_feature(project: Path) -> None:
    """As-of test: rewrite everything after the issue time; features must not move, the label must."""
    gold.build_artifacts()
    gold.build_day("2022-06-05")
    before = rows(project, "2022-06-05").set_index("ts")
    issue_ts = before.index[40]  # 10:00 bucket -> issue time 10:15

    # change every bucket that becomes known AFTER the issue time (ts' > ts), for A and B
    write_seg15(
        project,
        "2022-06-05",
        speed_sql=f"CASE WHEN ts > TIMESTAMP '{issue_ts}' THEN 5 ELSE 40 + slot % 20 END",
    )
    write_seg15(project, "2022-06-06", speed_sql="5")
    gold.build_day("2022-06-05")
    after = rows(project, "2022-06-05").set_index("ts")

    b, a = before.loc[issue_ts], after.loc[issue_ts]
    for col in FEATURES:
        assert (b[col] == a[col]) or (b[col] != b[col] and a[col] != a[col]), (
            f"{col} leaked future data"
        )
    assert b["y_ratio"] != a["y_ratio"]


def test_rain_after_issue_time_is_not_used(project: Path) -> None:
    gold.build_artifacts()
    gold.build_day("2022-06-05")
    before = rows(project, "2022-06-05").set_index("ts")
    write_weather(
        project, spike_at="2022-06-05 11:00"
    )  # covers 10:00-11:00, known only at 11:00
    gold.build_day("2022-06-05")
    after = rows(project, "2022-06-05").set_index("ts")

    early = before.index[(before.issue_time < "2022-06-05 11:00")]
    assert (before.loc[early, "rain_6h"] == after.loc[early, "rain_6h"]).all()
    assert after.loc[after.issue_time == "2022-06-05 11:00", "rain_1h"].iloc[0] == 99.0


def test_artifacts_use_train_window_only(project: Path) -> None:
    gold.build_artifacts()
    ff_before = duckdb.sql(
        f"SELECT * FROM '{gold._art('freeflow').as_posix()}'"
    ).fetchall()
    write_seg15(project, "2022-06-05", speed_sql="150")  # val day
    write_seg15(project, "2022-06-06", speed_sql="150")  # test day
    gold.build_artifacts()
    assert (
        duckdb.sql(f"SELECT * FROM '{gold._art('freeflow').as_posix()}'").fetchall()
        == ff_before
    )


def test_train_history_leaves_own_day_out(project: Path) -> None:
    """Train rows: hist_ratio must be the mean over the OTHER train days at the same slot."""
    for i, d in enumerate(
        DAYS[:4]
    ):  # constant speed per day: 20, 30, 40, 50 (weekdays 06-01..06-03)
        write_seg15(project, d, speed_sql=str(20 + 10 * i))
    gold.build_artifacts()
    ff = duckdb.sql(
        f"SELECT ff_speed FROM '{gold._art('freeflow').as_posix()}' WHERE from_loc = 1"
    ).fetchall()[0][0]
    gold.build_day("2022-06-02")
    r = rows(project, "2022-06-02")
    row = r[(r.target_ts.dt.date.astype(str) == "2022-06-02") & (r.from_loc == 1)].iloc[
        0
    ]
    # 06-01..06-03 are working days (06-04 is a Saturday); own day 06-02 (speed 30) is left out
    assert row.hist_ratio == pytest.approx(((20 + 40) / 2) / ff)
    assert row.y_ratio == pytest.approx(30 / ff)


def test_rows_straddling_a_split_boundary_are_purged(project: Path) -> None:
    gold.build_artifacts()
    gold.build_day("2022-06-04")  # last train day: targets after midnight fall in val
    r = rows(project, "2022-06-04")
    assert set(r.split) == {"train"}
    assert r.target_ts.max() < pd.Timestamp("2022-06-05")


def test_no_target_no_row_and_neighbours_are_joined(project: Path) -> None:
    write_seg15(
        project, "2022-06-05", where="NOT (x.from_loc = 1 AND hour(x.ts) = 12)"
    )  # A missing 12:xx
    gold.build_artifacts()
    gold.build_day("2022-06-05")
    r = rows(project, "2022-06-05")
    assert not (
        (r.target_ts.dt.hour == 12) & (r.target_ts.dt.date.astype(str) == "2022-06-05")
    ).any()
    assert r.y_ratio.notna().all()
    assert (r.down1_n == 1).all() and r.down1_ratio_lag0.notna().all()
    # A's own value is missing at 12:xx, so its lag0 is NULL there but last_ratio carries the last obs
    noon = r[r.ts.dt.hour == 12]
    assert noon.ratio_lag0.isna().all() and noon.last_ratio.notna().all()
