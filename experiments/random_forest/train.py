"""Random forest regression on y_ratio (bagging, a different tree family from boosting).

scikit-learn's forest needs a NaN-free matrix, so it uses the shared preprocessing without
scaling (clip -> median impute + missing flags; categories one-hot). Forests grow deep trees and
keep them in memory, so the default train sample is smaller than for the boosters.

    uv run python experiments/random_forest/train.py
    uv run python experiments/random_forest/train.py --n-estimators 300 --train-rows 500000
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from bkk_traffic.models import preprocess
from bkk_traffic.models.runner import Model, base_parser, run


class RandomForest(Model):
    name, family, task = "random_forest", "tree", "ratio"

    def __init__(self, **params):
        self.params = params

    def fit(self, train, tune, features, seed):
        # time of day as plain numbers is fine for trees; one-hot only the real categories
        self.prep_, self.cols_ = preprocess.build(
            features, scale=False, onehot_time=False
        )
        X = self.prep_.fit_transform(train[self.cols_])
        self.model_ = RandomForestRegressor(
            random_state=seed, n_jobs=-1, **self.params
        ).fit(X, train["y_ratio"].to_numpy())
        depth = max(e.get_depth() for e in self.model_.estimators_)
        return {**self.params, "max_tree_depth": depth, "n_design_columns": X.shape[1]}

    def predict(self, df):
        return self.model_.predict(self.prep_.transform(df[self.cols_]))

    def explain(self):
        return pd.DataFrame(
            {
                "feature": self.prep_.get_feature_names_out(),
                "value": self.model_.feature_importances_,
            }
        ).sort_values("value", ascending=False)


if __name__ == "__main__":
    p = base_parser(__doc__, default_train_rows=300_000)
    p.add_argument("--n-estimators", type=int, default=150)
    p.add_argument("--max-depth", type=int, default=20)
    p.add_argument("--min-samples-leaf", type=int, default=50)
    p.add_argument("--max-features", type=float, default=0.33)
    p.add_argument(
        "--max-samples", type=float, default=0.5, help="bootstrap fraction per tree"
    )
    a = p.parse_args()
    model = RandomForest(
        n_estimators=a.n_estimators,
        max_depth=a.max_depth,
        min_samples_leaf=a.min_samples_leaf,
        max_features=a.max_features,
        max_samples=a.max_samples,
    )
    run([model], a, Path(__file__).resolve().parent)
