"""Multi-layer perceptron (scikit-learn MLPRegressor) on y_ratio: a non-tree, non-linear model.

Uses the shared preprocessing with scaling (clip -> impute + missing flags -> standardise,
one-hot categories and hour x working day). Early stopping on an internal 10% split.

    uv run python experiments/mlp/train.py
    uv run python experiments/mlp/train.py --hidden 256,128,64 --max-iter 60
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPRegressor

from bkk_traffic.models import preprocess
from bkk_traffic.models.runner import Model, base_parser, run


class MLP(Model):
    name, family, task = "mlp", "neural", "ratio"

    def __init__(self, **params):
        self.params = params

    def fit(self, train, tune, features, seed):
        self.prep_, self.cols_ = preprocess.build(features, scale=True)
        X = self.prep_.fit_transform(train[self.cols_])
        self.model_ = MLPRegressor(
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            random_state=seed,
            verbose=True,
            **self.params,
        ).fit(X, train["y_ratio"].to_numpy(dtype=np.float32))
        return {
            **{k: str(v) for k, v in self.params.items()},
            "n_iter": self.model_.n_iter_,
            "best_validation_score": round(
                float(self.model_.best_validation_score_), 5
            ),
            "n_design_columns": X.shape[1],
        }

    def predict(self, df):
        return self.model_.predict(self.prep_.transform(df[self.cols_]))


if __name__ == "__main__":
    p = base_parser(__doc__, default_train_rows=1_000_000)
    p.add_argument("--hidden", default="128,64", help="hidden layer sizes, comma list")
    p.add_argument("--alpha", type=float, default=1e-4, help="L2 penalty")
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--max-iter", type=int, default=40, help="max epochs")
    a = p.parse_args()
    model = MLP(
        hidden_layer_sizes=tuple(int(x) for x in a.hidden.split(",")),
        alpha=a.alpha,
        learning_rate_init=a.learning_rate,
        batch_size=a.batch_size,
        max_iter=a.max_iter,
    )
    run([model], a, Path(__file__).resolve().parent)
