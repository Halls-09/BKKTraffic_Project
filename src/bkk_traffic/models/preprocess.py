"""Preprocessing for models that need a dense, numeric, NaN-free matrix (linear, MLP, random forest).

Tree boosters (LightGBM, HistGradientBoosting) do NOT use this: they handle NaN and categories natively.

    numbers   clip to train 0.1%-99.9% -> median impute + missing-indicator columns -> (standardise)
    one-hot   road_class, from/to_point_type, target_hour, target_dow, target_hour x working day
              (a linear model cannot learn the daily profile from one numeric hour column)

Everything is fitted on the train sample only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from bkk_traffic.models.dataset import CATEGORICAL

ONEHOT_EXTRA = ["target_hour", "target_dow"]


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip each column to its train quantiles (NaN kept). Extremes hurt linear models and MLPs."""

    def __init__(self, lower: float = 0.001, upper: float = 0.999):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=np.float64), self.lo_, self.hi_)


def as_float32(X):
    return np.asarray(X, dtype=np.float32)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """hour x working-day interaction (the daily profile differs on working days and days off)."""
    if {"target_hour", "is_working_day"} <= set(df.columns):
        df["hour_x_workday"] = (
            df["target_hour"].astype("Int64").astype(str)
            + "_"
            + df["is_working_day"].astype("Int64").astype(str)
        )
    return df


def input_columns(
    features: list[str], onehot_time: bool = True
) -> tuple[list[str], list[str]]:
    """(numeric, one-hot) input columns for the given feature list."""
    onehot = [c for c in CATEGORICAL if c in features]
    if onehot_time:
        onehot += [c for c in ONEHOT_EXTRA if c in features]
        if {"target_hour", "is_working_day"} <= set(features):
            onehot.append("hour_x_workday")
    numeric = [c for c in features if c not in onehot]
    return numeric, onehot


def build(
    features: list[str], scale: bool = True, onehot_time: bool = True
) -> tuple[Pipeline, list[str]]:
    """Unfitted preprocessing pipeline + the DataFrame columns it expects (call add_derived first)."""
    numeric, onehot = input_columns(features, onehot_time)
    num_steps = [
        ("clip", QuantileClipper()),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    ct = ColumnTransformer(
        [
            ("num", Pipeline(num_steps), numeric),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=200,
                    sparse_output=False,
                    dtype=np.float32,
                ),
                onehot,
            ),
        ]
    )
    prep = Pipeline(
        [
            ("ct", ct),
            ("f32", FunctionTransformer(as_float32, feature_names_out="one-to-one")),
        ]
    )
    return prep, numeric + onehot
