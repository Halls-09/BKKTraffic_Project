"""Metrics from proposal 9.2, shared by every model (baselines, linear, LightGBM, ...).

Every model is reduced to a **congestion score**: higher = more likely congested.
  * a ratio regressor:   score = -predicted ratio      (congested when pred_ratio < thr)
  * a classifier:        score = P(congested)
The decision threshold is chosen on validation (max F1) and reused unchanged on test.

Headline metrics use target times inside the evaluation hours (config transform.itic.eval_hours,
D5 = [06:00, 22:00)); "all hours" versions are reported too.

    f1, precision, recall      class "ติด" (y_ratio < 0.5)                 primary metric
    recall_onset               share of "เริ่มติดใหม่" rows predicted congested   guardrail
    mae, rmse                  of the predicted ratio (regressors only)          guardrail
    f1_peak / f1_rain          F1 in rush hours / when it rains at issue time
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from bkk_traffic.config import load_config


def _cfg() -> dict:
    c = load_config()
    return {
        "eval_hours": c["transform"]["itic"]["eval_hours"],
        "peak_hours": c["evaluate"]["peak_hours"],
        "rain_mm": float(c["evaluate"]["rain_mm"]),
    }


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """Threshold on `score` (predict congested when score >= thr) that maximises F1."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(score, dtype=np.float64)
    ok = ~np.isnan(s)
    p, r, t = precision_recall_curve(y[ok], s[ok])
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)[:-1]
    i = int(np.argmax(f1))
    return float(t[i]), float(f1[i])


def _f1_parts(y: np.ndarray, yhat: np.ndarray) -> dict:
    tp = int(np.sum(y & yhat))
    fp = int(np.sum(~y & yhat))
    fn = int(np.sum(y & ~yhat))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"f1": f1, "precision": precision, "recall": recall}


def evaluate(pred: pd.DataFrame, threshold: float, prefix: str = "") -> dict:
    """Metrics for one split.

    `pred` columns: y_ratio, y_congested, is_onset, target_ts, rain_1h, score,
    and pred_ratio (NaN for classifiers).
    """
    cfg = _cfg()
    h0, h1 = cfg["eval_hours"]
    hour = pred["target_ts"].dt.hour.to_numpy()
    y = pred["y_congested"].to_numpy() == 1
    yhat = pred["score"].to_numpy() >= threshold
    onset = pred["is_onset"].to_numpy() == 1
    in_eval = (hour >= h0) & (hour < h1)
    peak = np.isin(hour, cfg["peak_hours"]) & in_eval
    rain = (pred["rain_1h"].to_numpy() > cfg["rain_mm"]) & in_eval
    has_ratio = pred["pred_ratio"].notna().any()

    def block(mask: np.ndarray, tag: str) -> dict:
        out = {f"{k}{tag}": v for k, v in _f1_parts(y[mask], yhat[mask]).items()}
        out[f"recall_onset{tag}"] = (
            float(np.mean(yhat[mask & onset])) if (mask & onset).any() else float("nan")
        )
        if has_ratio:
            err = pred["pred_ratio"].to_numpy()[mask] - pred["y_ratio"].to_numpy()[mask]
            ok = ~np.isnan(err)
            out[f"mae{tag}"] = (
                float(np.mean(np.abs(err[ok]))) if ok.any() else float("nan")
            )
            out[f"rmse{tag}"] = (
                float(np.sqrt(np.mean(err[ok] ** 2))) if ok.any() else float("nan")
            )
        out[f"n{tag}"] = int(mask.sum())
        return out

    m = {
        **block(in_eval, ""),
        **block(np.ones_like(in_eval), "_allhours"),
        **{
            k: v
            for k, v in block(peak, "_peak").items()
            if not k.startswith(("rmse", "precision"))
        },
        **{
            k: v
            for k, v in block(rain, "_rain").items()
            if not k.startswith(("rmse", "precision"))
        },
        "share_congested": float(np.mean(y[in_eval])),
    }
    return {f"{prefix}{k}": v for k, v in m.items()}


def by_hour(pred: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Error analysis table: metrics per target hour (proposal 9.2 'MAE ตามชั่วโมงเป้าหมาย')."""
    rows = []
    for h, g in pred.groupby(pred["target_ts"].dt.hour):
        y = g["y_congested"].to_numpy() == 1
        yhat = g["score"].to_numpy() >= threshold
        r = {
            "target_hour": int(h),
            "n": len(g),
            "share_congested": float(y.mean()),
            **_f1_parts(y, yhat),
        }
        if g["pred_ratio"].notna().any():
            r["mae"] = float(np.nanmean(np.abs(g["pred_ratio"] - g["y_ratio"])))
        rows.append(r)
    return pd.DataFrame(rows)
