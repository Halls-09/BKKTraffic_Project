"""scikit-learn HistGradientBoostingRegressor on y_ratio: a second gradient-boosting implementation
to check that LightGBM's result is not tool-specific.

NaN and categories (pandas category dtype) are handled natively. Early stopping uses an internal
10% split of the train sample (sklearn's built-in), not the validation split.

    uv run python experiments/hist_gbm/train.py
"""

from __future__ import annotations

from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor

from bkk_traffic.models.runner import Model, base_parser, run


class HistGBM(Model):
    name, family, task = "hist_gbm", "tree", "ratio"

    def __init__(self, **params):
        self.params = params

    def fit(self, train, tune, features, seed):
        self.features_ = features
        self.model_ = HistGradientBoostingRegressor(
            categorical_features="from_dtype",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=seed,
            **self.params,
        ).fit(train[features], train["y_ratio"])
        return {**self.params, "n_iter": self.model_.n_iter_}

    def predict(self, df):
        return self.model_.predict(df[self.features_])


if __name__ == "__main__":
    p = base_parser(__doc__, default_train_rows=2_000_000)
    p.add_argument(
        "--loss", default="squared_error", help="squared_error | absolute_error"
    )
    p.add_argument("--learning-rate", type=float, default=0.1)
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--max-leaf-nodes", type=int, default=127)
    p.add_argument("--min-samples-leaf", type=int, default=200)
    p.add_argument("--l2", type=float, default=1.0)
    a = p.parse_args()
    model = HistGBM(
        loss=a.loss,
        learning_rate=a.learning_rate,
        max_iter=a.max_iter,
        max_leaf_nodes=a.max_leaf_nodes,
        min_samples_leaf=a.min_samples_leaf,
        l2_regularization=a.l2,
    )
    run([model], a, Path(__file__).resolve().parent)
