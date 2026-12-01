"""Metrics shared by every model so baselines and LightGBM are compared on equal terms."""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Threshold maximising F1 — choose on VALID only, then reuse on test."""
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.nanargmax(f1[:-1])]) if len(t) else 0.5


def binary_metrics(y, score, threshold: float, is_prob: bool = True) -> dict:
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score, dtype=float)
    pred = score >= threshold
    out = {
        "n": len(y),
        "pos_rate": y.mean(),
        "pr_auc": average_precision_score(y, score)
        if y.any() and not y.all()
        else np.nan,
        "roc_auc": roc_auc_score(y, score) if y.any() and not y.all() else np.nan,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "accuracy": (pred == y).mean(),
    }
    out["brier"] = brier_score_loss(y, np.clip(score, 0, 1)) if is_prob else np.nan
    out["log_loss"] = (
        log_loss(y, np.clip(score, 1e-6, 1 - 1e-6), labels=[False, True])
        if is_prob
        else np.nan
    )
    out["ece"] = expected_calibration_error(y, score) if is_prob else np.nan
    return out


def expected_calibration_error(y, p, n_bins: int = 15) -> float:
    """|mean predicted − observed rate| averaged over equal-count bins, weighted by size."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    bins = np.array_split(order, n_bins)
    return float(
        sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in bins if len(b)) / len(y)
    )


def threshold_free_metrics(y, score, current=None) -> dict:
    """Metrics that need no threshold (safe to compare models on any fold)."""
    y = np.asarray(y, bool)
    s = np.asarray(score, float)
    out = {
        "pr_auc": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "log_loss": log_loss(y, np.clip(s, 1e-6, 1 - 1e-6), labels=[False, True]),
        "brier": brier_score_loss(y, np.clip(s, 0, 1)),
        "ece": expected_calibration_error(y, s),
    }
    p, r, _ = precision_recall_curve(y, s)
    out["best_f1"] = float(np.nanmax(2 * p * r / np.clip(p + r, 1e-12, None)))
    if current is not None:
        free = ~np.asarray(current, bool)
        out["onset_pr_auc"] = average_precision_score(y[free], s[free])
    return out


def transition_metrics(y, score, current, threshold: float) -> dict:
    """Split by current state: onset detection (free now) vs clearance (jammed now)."""
    y, current = np.asarray(y, bool), np.asarray(current, bool)
    score = np.asarray(score, float)
    pred = score >= threshold
    free, jam = ~current, current
    onset = free & y
    clear = jam & ~y
    return {
        "onset_pr_auc": average_precision_score(
            y[free], score[free]
        ),  # among free-now rows
        "onset_recall": pred[onset].mean(),  # caught new jams
        "onset_precision": (y[free & pred]).mean() if (free & pred).any() else 0.0,
        "clear_recall": (~pred[clear]).mean(),  # correctly said "will clear"
    }


def precision_at_ks(
    df: pl.DataFrame,
    score_col: str,
    ks=(20, 50, 100),
    y_col: str = "target_congested",
    time_col: str = "ts",
) -> dict:
    """Precision@K for several K with one ranking pass: {'p_at_20': ..., ...}."""
    ranked = (
        df.select(time_col, score_col, y_col)
        .with_columns(
            pl.col(score_col)
            .rank("ordinal", descending=True)
            .over(time_col)
            .alias("_r")
        )
        .filter(pl.col("_r") <= max(ks))
    )
    return {
        f"p_at_{k}": ranked.filter(pl.col("_r") <= k)
        .group_by(time_col)
        .agg(pl.col(y_col).cast(pl.Float64).mean())
        .get_column(y_col)
        .mean()
        for k in ks
    }


def precision_at_k(
    df: pl.DataFrame,
    score_col: str,
    k: int = 50,
    y_col: str = "target_congested",
    time_col: str = "ts",
) -> float:
    """Per timestamp, rank segments by score; mean share of top-k that really jam."""
    return (
        df.select(time_col, score_col, y_col)
        .with_columns(
            pl.col(score_col)
            .rank("ordinal", descending=True)
            .over(time_col)
            .alias("_r")
        )
        .filter(pl.col("_r") <= k)
        .group_by(time_col)
        .agg(pl.col(y_col).cast(pl.Float64).mean())
        .get_column(y_col)
        .mean()
    )
