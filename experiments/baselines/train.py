"""Proposal baselines (9.1), evaluated with the same runner as every other model.

    B0_persistence   ratio in 1 hour = ratio now
                     (ratio_lag0; if missing -> last_ratio up to 6 h old -> hist_ratio -> train mean)
    B1_hist          ratio in 1 hour = historical average of that segment, 15-min slot and day type
                     (hist_ratio, computed from train only; if missing -> train mean)

Nothing is learned except the fallback constant (train mean of y_ratio).

    uv run python experiments/baselines/train.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bkk_traffic.models.runner import Model, base_parser, run


def _col(df: pd.DataFrame, c: str) -> np.ndarray:
    return df[c].to_numpy(dtype=np.float64)


class Persistence(Model):
    name, family, task = "B0_persistence", "baseline", "ratio"

    def fit(self, train, tune, features, seed):
        self.fallback_ = float(train["y_ratio"].mean())
        return {"fallback": round(self.fallback_, 4)}

    def predict(self, df):
        v = _col(df, "ratio_lag0")
        for c in ("last_ratio", "hist_ratio"):
            v = np.where(np.isnan(v), _col(df, c), v)
        return np.where(np.isnan(v), self.fallback_, v)


class HistoricalAverage(Model):
    name, family, task = "B1_hist", "baseline", "ratio"

    def fit(self, train, tune, features, seed):
        self.fallback_ = float(train["y_ratio"].mean())
        return {"fallback": round(self.fallback_, 4)}

    def predict(self, df):
        v = _col(df, "hist_ratio")
        return np.where(np.isnan(v), self.fallback_, v)


if __name__ == "__main__":
    args = base_parser(__doc__, default_train_rows=200_000).parse_args()
    run([Persistence(), HistoricalAverage()], args, Path(__file__).resolve().parent)
