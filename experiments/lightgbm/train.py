"""LightGBM regression on y_ratio (proposal B2: "LightGBM regression, early stopping on validation").

Trees need no scaling / imputation: NaN is handled natively and road_class / point types are
passed as pandas categories. Early stopping uses the validation sample ("tune"); the decision
threshold is chosen on the full validation split by the runner.

    uv run python experiments/lightgbm/train.py
    uv run python experiments/lightgbm/train.py --train-rows 4000000 --num-leaves 255
    uv run python experiments/lightgbm/train.py --objective binary      # classifier on y_congested
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import pandas as pd

from bkk_traffic.models.runner import Model, base_parser, run


class LightGBMModel(Model):
    family = "tree"

    def __init__(self, objective: str, params: dict, rounds: int, early_stop: int):
        self.objective = objective
        self.task = "congested" if objective == "binary" else "ratio"
        self.name = "lightgbm" if self.task == "ratio" else "lightgbm_binary"
        self.params = params
        self.rounds = rounds
        self.early_stop = early_stop

    def fit(self, train, tune, features, seed):
        self.features_ = features
        target = "y_congested" if self.task == "congested" else "y_ratio"
        metric = "binary_logloss" if self.task == "congested" else "l1"
        params = {
            "objective": self.objective,
            "metric": metric,
            "seed": seed,
            "deterministic": True,
            "force_row_wise": True,
            "verbosity": -1,
            **self.params,
        }
        dtr = lgb.Dataset(train[features], train[target], free_raw_data=True)
        dtu = lgb.Dataset(tune[features], tune[target], reference=dtr)
        log = {}
        self.booster_ = lgb.train(
            params,
            dtr,
            num_boost_round=self.rounds,
            valid_sets=[dtu],
            valid_names=["tune"],
            callbacks=[
                lgb.early_stopping(self.early_stop, verbose=False),
                lgb.log_evaluation(100),
                lgb.record_evaluation(log),
            ],
        )
        best = self.booster_.best_iteration
        return {
            "objective": self.objective,
            "best_iteration": best,
            f"tune_{metric}": round(log["tune"][metric][best - 1], 5),
            **{k: v for k, v in self.params.items()},
        }

    def predict(self, df):
        return self.booster_.predict(
            df[self.features_], num_iteration=self.booster_.best_iteration
        )

    def explain(self):
        return pd.DataFrame(
            {
                "feature": self.booster_.feature_name(),
                "value": self.booster_.feature_importance("gain"),
                "split_count": self.booster_.feature_importance("split"),
            }
        ).sort_values("value", ascending=False)


if __name__ == "__main__":
    p = base_parser(__doc__, default_train_rows=2_000_000)
    p.add_argument(
        "--objective",
        default="regression",
        help="regression | regression_l1 | huber | binary",
    )
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--num-leaves", type=int, default=127)
    p.add_argument("--min-data-in-leaf", type=int, default=200)
    p.add_argument("--feature-fraction", type=float, default=0.8)
    p.add_argument("--bagging-fraction", type=float, default=0.8)
    p.add_argument("--lambda-l2", type=float, default=1.0)
    p.add_argument(
        "--rounds",
        type=int,
        default=3000,
        help="max boosting rounds (early stopping decides)",
    )
    p.add_argument("--early-stop", type=int, default=100)
    p.add_argument("--threads", type=int, default=0, help="0 = all cores")
    a = p.parse_args()
    params = {
        "learning_rate": a.learning_rate,
        "num_leaves": a.num_leaves,
        "min_data_in_leaf": a.min_data_in_leaf,
        "feature_fraction": a.feature_fraction,
        "bagging_fraction": a.bagging_fraction,
        "bagging_freq": 1,
        "lambda_l2": a.lambda_l2,
        "num_threads": a.threads,
    }
    run(
        [LightGBMModel(a.objective, params, a.rounds, a.early_stop)],
        a,
        Path(__file__).resolve().parent,
    )
