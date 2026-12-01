import numpy as np
import polars as pl

from bkk_traffic.evaluate import (
    binary_metrics,
    expected_calibration_error,
    precision_at_k,
    precision_at_ks,
    threshold_free_metrics,
)

rng = np.random.default_rng(0)
P = rng.uniform(0, 1, 20000)
Y = rng.uniform(0, 1, 20000) < P  # perfectly calibrated by construction


def test_ece_small_when_calibrated_and_large_when_not():
    assert expected_calibration_error(Y, P) < 0.02
    assert expected_calibration_error(Y, np.clip(P + 0.2, 0, 1)) > 0.15


def test_threshold_free_metrics_consistent_with_binary_metrics():
    tf = threshold_free_metrics(Y, P, current=rng.uniform(size=Y.size) < 0.3)
    bm = binary_metrics(Y, P, 0.5)
    for k in ("pr_auc", "roc_auc", "brier", "log_loss", "ece"):
        assert abs(tf[k] - bm[k]) < 1e-9
    assert bm["f1"] <= tf["best_f1"] + 1e-9
    assert 0 <= tf["onset_pr_auc"] <= 1


def test_precision_at_ks_matches_single_k():
    df = pl.DataFrame(
        {"ts": np.repeat(np.arange(40), 500), "s": P, "target_congested": Y}
    )
    multi = precision_at_ks(df, "s", (10, 50))
    assert abs(multi["p_at_10"] - precision_at_k(df, "s", 10)) < 1e-12
    assert abs(multi["p_at_50"] - precision_at_k(df, "s", 50)) < 1e-12
