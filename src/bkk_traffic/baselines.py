"""Phase-1 baselines, reproducible outside notebook 02 (which never saved B3).

B1  persistence            score = is_congested
B1c persistence (1-ratio)  score = 1 - clip(ratio, 0, 1)
B2  historical profile     score = gold hist_pct_congested_t60 (silver), null -> train mean
B3  logistic regression    median impute + missing indicators -> standardize -> logistic,
                           fit on the same 10% hash sample of train as notebook 02
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from bkk_traffic.config_2 import TARGET_CLS
from bkk_traffic.data import load_split

LR_FEATURES = [
    "is_congested",
    "ratio",
    "speed_kmh",
    "n_obs",
    "ratio_lag_15m",
    "ratio_lag_30m",
    "ratio_lag_45m",
    "ratio_lag_60m",
    "ratio_diff_15m",
    "speed_diff_15m",
    "ratio_roll_mean_1h",
    "speed_roll_std_1h",
    "congested_slots_last_1h",
    "hist_avg_ratio_t",
    "hist_pct_congested_t",
    "hist_avg_ratio_t60",
    "hist_pct_congested_t60",
    "ratio_vs_hist_t",
    "downstream_avg_ratio_t",
    "downstream_min_ratio_t",
    "downstream_pct_congested_t",
    "district_avg_ratio_t",
    "district_pct_congested_t",
    "precip_mm",
    "precip_3h_mm",
    "is_rain_x_rush",
    "traffy_traffic_last_1h",
    "traffy_flood_last_3h",
    "target_hour_sin",
    "target_hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_holiday",
    "is_payday",
    "is_friday_evening",
    "is_payday_evening",
    "free_flow_kmh",
]
# Columns a frame needs for score_all()
NEEDED = sorted(set(LR_FEATURES) | {"ratio", "is_congested", "hist_pct_congested_t60"})


@dataclass
class Baselines:
    logreg: Pipeline
    prior: float
    hist_fill: float

    def score_all(self, df: pl.DataFrame) -> dict[str, np.ndarray]:
        """Scores for every baseline on a frame holding NEEDED columns (raw hist mode)."""
        X = df.select(pl.col(LR_FEATURES).cast(pl.Float64)).to_numpy()
        return {
            "B1 persistence": df["is_congested"].cast(pl.Float64).to_numpy(),
            "B1c persistence (1-ratio)": (1 - df["ratio"].clip(0, 1)).to_numpy(),
            "B2 historical profile": df["hist_pct_congested_t60"]
            .fill_null(self.hist_fill)
            .to_numpy(),
            "B3 logistic regression": self.logreg.predict_proba(X)[:, 1],
        }


def fit_baselines(sample_frac: float = 0.10) -> Baselines:
    train = load_split("train", LR_FEATURES + [TARGET_CLS], sample_frac=sample_frac)
    logreg = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0),
    )
    logreg.fit(
        train.select(pl.col(LR_FEATURES).cast(pl.Float64)).to_numpy(),
        train[TARGET_CLS].to_numpy(),
    )
    return Baselines(
        logreg=logreg,
        prior=float(train[TARGET_CLS].mean()),
        hist_fill=float(train["hist_pct_congested_t60"].mean()),
    )
