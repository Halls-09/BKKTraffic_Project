"""Linear models: Ridge regression on y_ratio and Logistic regression on y_congested.

Preprocessing: bkk_traffic.models.preprocess (clip -> impute + missing flags -> standardise,
one-hot categories and hour x working day). Hyper-parameter grid chosen on the validation
sample: Ridge alpha by MAE, Logistic C by F1.

    uv run python experiments/linear/train.py
    uv run python experiments/linear/train.py --models ridge --alphas 1,10,100
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from bkk_traffic.models import evaluate, preprocess
from bkk_traffic.models.runner import EVAL_COLS, PRED_CLIP, Model, base_parser, run


class _Linear(Model):
    family = "linear"

    def __init__(self, grid: list[float]):
        self.grid = grid

    def _design(self, train, tune, features):
        self.prep_, self.cols_ = preprocess.build(features, scale=True)
        Xtr = self.prep_.fit_transform(train[self.cols_])
        Xtu = self.prep_.transform(tune[self.cols_])
        return Xtr, Xtu

    def explain(self):
        names = self.prep_.get_feature_names_out()
        coef = np.ravel(self.model_.coef_)
        return pd.DataFrame({"feature": names, "value": coef}).sort_values(
            "value", key=np.abs, ascending=False
        )


class RidgeModel(_Linear):
    name, task = "ridge", "ratio"

    def fit(self, train, tune, features, seed):
        Xtr, Xtu = self._design(train, tune, features)
        best, tried = None, {}
        for alpha in self.grid:
            m = Ridge(alpha=alpha).fit(Xtr, train["y_ratio"].to_numpy())
            pr = np.clip(m.predict(Xtu), *PRED_CLIP)
            met = evaluate.evaluate(
                tune[EVAL_COLS].assign(pred_ratio=pr, score=-pr), threshold=-0.5
            )
            tried[alpha] = round(met["mae"], 5)
            if best is None or met["mae"] < best[0]:
                best = (met["mae"], alpha, m)
        self.model_ = best[2]
        return {
            "alpha": best[1],
            "tune_mae_by_alpha": str(tried),
            "n_design_columns": Xtr.shape[1],
        }

    def predict(self, df):
        return self.model_.predict(self.prep_.transform(df[self.cols_]))


class LogisticModel(_Linear):
    name, task = "logistic", "congested"

    def fit(self, train, tune, features, seed):
        Xtr, Xtu = self._design(train, tune, features)
        y = train["y_congested"].to_numpy() == 1
        best, tried = None, {}
        for C in self.grid:
            m = LogisticRegression(C=C, max_iter=500, random_state=seed).fit(Xtr, y)
            pp = m.predict_proba(Xtu)[:, 1]
            _, f1 = evaluate.best_f1_threshold(tune["y_congested"] == 1, pp)
            tried[C] = round(f1, 5)
            if best is None or f1 > best[0]:
                best = (f1, C, m)
        self.model_ = best[2]
        return {
            "C": best[1],
            "tune_f1_by_C": str(tried),
            "n_design_columns": Xtr.shape[1],
        }

    def predict(self, df):
        return self.model_.predict_proba(self.prep_.transform(df[self.cols_]))[:, 1]


if __name__ == "__main__":
    p = base_parser(__doc__, default_train_rows=500_000)
    p.add_argument(
        "--models", default="ridge,logistic", help="ridge, logistic (comma list)"
    )
    p.add_argument("--alphas", default="0.1,1,10,100", help="Ridge alpha grid")
    p.add_argument("--Cs", default="0.01,0.1,1", help="Logistic C grid")
    a = p.parse_args()
    chosen = {m.strip() for m in a.models.split(",")}
    models = []
    if "ridge" in chosen:
        models.append(RidgeModel([float(x) for x in a.alphas.split(",")]))
    if "logistic" in chosen:
        models.append(LogisticModel([float(x) for x in a.Cs.split(",")]))
    run(models, a, Path(__file__).resolve().parent)
