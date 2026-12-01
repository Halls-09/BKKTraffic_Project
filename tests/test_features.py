import polars as pl
import pytest

from bkk_traffic.config_2 import FEATURES_TABLE
from bkk_traffic.data import connect
from bkk_traffic.features_2 import (
    ENGINEERED,
    fold_expr,
    label_separability,
    load_features,
)

HIST_COLS = [
    "hist_pct_congested_t60",
    "hist_avg_ratio_t60",
    "hist_avg_speed_t60",
    "hist_pct_congested_t",
    "hist_avg_ratio_t",
    "hist_avg_speed_t",
]


@pytest.fixture(scope="module")
def train_oof():
    return load_features("train", sample_frac=0.05, hist="oof")


def test_oof_hist_constant_within_group_and_fold(train_oof):
    """The property that makes OOF leak-free: a row's own label cannot move its feature."""
    folds = (
        connect()
        .sql(
            f"SELECT seg_id, ts, {fold_expr('target_ts::DATE')} AS fold60 FROM {FEATURES_TABLE} "
            "WHERE split = 'train'"
        )
        .pl()
    )
    df = train_oof.join(folds, on=["seg_id", "ts"])
    n_vals = df.group_by(
        "seg_id", "target_hour", "target_minute", "day_type", "fold60"
    ).agg(pl.col("hist_pct_congested_t60").n_unique())
    assert n_vals["hist_pct_congested_t60"].max() == 1


def test_oof_hist_does_not_separate_labels(train_oof):
    assert label_separability(train_oof) < 0.05


def test_loo_style_feature_is_flagged(train_oof):
    """Sanity-check the guard itself: a leave-one-out encoding must be caught."""
    grp = ["seg_id", "target_hour", "target_minute", "day_type"]
    y = pl.col("target_congested").cast(pl.Float64)
    loo = train_oof.with_columns(
        ((y.sum().over(grp) - y) / (pl.len().over(grp) - 1)).alias("loo")
    )
    assert label_separability(loo, "loo") > 0.99


def test_valid_uses_full_train_profile():
    va = load_features("valid", sample_frac=0.01, hist="oof")
    null_rate = va.select(pl.col(HIST_COLS).is_null().mean()).row(0)
    assert max(null_rate) < 0.05  # gold-derived profile is a bit sparser than silver's
    assert va["hist_pct_congested_t60"].is_between(0, 1).all()


def test_modes_align_row_by_row():
    raw = load_features("valid", sample_frac=0.005, hist="raw")
    oof = load_features("valid", sample_frac=0.005, hist="oof")
    assert raw.select("seg_id", "ts").equals(oof.select("seg_id", "ts"))
    assert set(ENGINEERED) <= set(oof.columns)
    assert oof["target_congested"].null_count() == 0
    # same quantity, two sources (silver vs gold-derived): should agree closely
    diff = (raw["hist_pct_congested_t60"] - oof["hist_pct_congested_t60"]).abs().mean()
    assert diff < 0.08
