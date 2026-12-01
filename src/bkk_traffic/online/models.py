"""Models of the online system.

LightGBM champion / challenger
    trained on an expanding window up to a cutoff with out-of-fold historical profiles
    (bkk_traffic.features_2.load_rows), the last `holdout_days` used for early stopping and the
    decision threshold; registered in the MLflow Model Registry under aliases `champion` / `challenger`
SGD online learner
    logistic regression updated with partial_fit every tick on outcomes that have just arrived;
    always scored in shadow next to the champion (state in data/online/state/sgd.joblib)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score

from bkk_traffic.models.evaluate import best_f1_threshold
from bkk_traffic.online import monitor
from bkk_traffic.online import settings as S

R = S.O["retrain"]
SGD_FILE = S.STATE / "sgd.joblib"
SGD_BASE = ["ratio", "ratio_roll_mean_1h", "congested_slots_last_1h", "ratio_lag_15m", "ratio_diff_15m",
            "downstream_avg_ratio_t", "downstream_pct_congested_t", "district_avg_ratio_t", "district_pct_congested_t",
            "precip_mm", "precip_3h_mm", "target_hour_sin", "target_hour_cos", "is_weekend", "is_holiday",
            "free_flow_kmh"]  # fmt: skip
SGD_FEATURES = SGD_BASE + ["hist_pct_congested_t60", "hist_avg_ratio_t60", "hist_pct_congested_t",
                           "hist_avg_ratio_t", "ratio_vs_hist_t"]  # fmt: skip


def _eval_mask(df: pl.DataFrame) -> np.ndarray:
    h = df["target_hour"].to_numpy()
    return (h >= S.EVAL_HOURS[0]) & (h < S.EVAL_HOURS[1])


# ----------------------------------------------------------------------------------- LightGBM
def train_lightgbm(cutoff: datetime) -> tuple[lgb.Booster, dict]:
    """Expanding window of every outcome known by `cutoff`."""
    from bkk_traffic.config_2 import CATEGORICAL
    from bkk_traffic.features_2 import (
        category_levels,
        load_rows,
        model_features,
        to_pandas_X,
    )

    hold = cutoff - timedelta(days=int(R["holdout_days"]))
    frac = float(R["sample_frac"])
    fit = load_rows(f"target_ts < {S.ts_literal(hold)}", fit=True, profile_where=f"target_ts < {S.ts_literal(hold)}",
                    sample_frac=frac, seed=S.SEED)  # fmt: skip
    val = load_rows(f"ts >= {S.ts_literal(hold)} AND target_ts + INTERVAL 15 MINUTE <= {S.ts_literal(cutoff)}",
                    fit=False, profile_where=f"target_ts < {S.ts_literal(hold)}", sample_frac=min(1.0, 3 * frac),
                    seed=S.SEED + 1)  # fmt: skip
    feats = model_features(fit, engineered=False)
    levels = category_levels()
    cats = [c for c in CATEGORICAL if c in feats]
    Xf, Xv = to_pandas_X(fit, feats, levels), to_pandas_X(val, feats, levels)
    yf = fit["target_congested"].cast(pl.Int8).to_numpy()
    yv = val["target_congested"].cast(pl.Int8).to_numpy()
    cfg = dict(S.O["lightgbm"])
    rounds, stop = (
        int(cfg.pop("num_boost_round")),
        int(cfg.pop("early_stopping_rounds")),
    )
    params = {**cfg, "seed": S.SEED, "verbosity": -1, "metric": "binary_logloss"}
    dtr = lgb.Dataset(Xf, label=yf, categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(Xv, label=yv, reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(stop, verbose=False)])  # fmt: skip
    best = booster.best_iteration or booster.current_iteration()
    pv = booster.predict(Xv, num_iteration=best)
    ev = _eval_mask(val)
    thr, f1 = best_f1_threshold(yv[ev], pv[ev])
    imp = pd.Series(booster.feature_importance("gain", iteration=best), index=feats)
    imp = imp / max(imp.sum(), 1e-12)
    ref, score_ref = monitor.reference(Xf, pv[ev])
    meta = {
        "cutoff": cutoff.isoformat(), "holdout_from": hold.isoformat(), "features": feats,
        "levels": {k: list(v) for k, v in levels.items()}, "threshold": float(thr), "best_iteration": int(best),
        "n_fit": len(yf), "n_holdout": len(yv), "jam_rate": float(yf.mean()),
        "holdout": {"pr_auc": float(average_precision_score(yv[ev], pv[ev])), "f1": float(f1)},
        "importance": {k: float(v) for k, v in imp.items()}, "ref": ref, "score_ref": score_ref,
    }  # fmt: skip
    return booster, meta


def _mlflow():
    import mlflow

    mlflow.set_tracking_uri(S.MLFLOW_URI)
    if mlflow.get_experiment_by_name(S.EXPERIMENT) is None:
        mlflow.create_experiment(S.EXPERIMENT, artifact_location=S.ARTIFACTS.as_uri())
    mlflow.set_experiment(S.EXPERIMENT)
    return mlflow


def register(booster: lgb.Booster, meta: dict, alias: str) -> str:
    """Log + register a new model version and point `alias` at it. Returns the version."""
    mlflow = _mlflow()
    from mlflow import MlflowClient

    with mlflow.start_run(run_name=f"lgbm-cutoff-{meta['cutoff'][:16]}"):
        mlflow.log_params({"cutoff": meta["cutoff"], "threshold": meta["threshold"], "n_fit": meta["n_fit"],
                           "best_iteration": meta["best_iteration"], **{f"lgb_{k}": v for k, v in S.O["lightgbm"].items()}})  # fmt: skip
        mlflow.log_metrics({"holdout_pr_auc": meta["holdout"]["pr_auc"], "holdout_f1": meta["holdout"]["f1"],
                            "train_jam_rate": meta["jam_rate"]})  # fmt: skip
        mlflow.log_dict(meta, "meta.json")
        info = mlflow.lightgbm.log_model(
            booster, artifact_path="model", registered_model_name=S.MODEL_NAME
        )
    version = str(info.registered_model_version)
    MlflowClient().set_registered_model_alias(S.MODEL_NAME, alias, version)
    return version


def set_alias(alias: str, version: str | None) -> None:
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    _mlflow()
    client = MlflowClient()
    if version is None:
        try:
            client.delete_registered_model_alias(S.MODEL_NAME, alias)
        except MlflowException as e:  # no model / alias yet: nothing to delete
            print(f"alias {alias!r} not removed: {e.error_code}", flush=True)
    else:
        client.set_registered_model_alias(S.MODEL_NAME, alias, version)


@dataclass
class Loaded:
    version: str
    booster: lgb.Booster
    meta: dict

    @property
    def threshold(self) -> float:
        return float(self.meta["threshold"])

    @property
    def cutoff(self) -> datetime:
        return datetime.fromisoformat(self.meta["cutoff"])

    def X(self, rows: pl.DataFrame) -> pd.DataFrame:
        from bkk_traffic.features_2 import to_pandas_X

        return to_pandas_X(rows, self.meta["features"], self.meta["levels"])

    def predict(self, rows: pl.DataFrame) -> np.ndarray:
        return self.booster.predict(
            self.X(rows), num_iteration=int(self.meta["best_iteration"])
        ).astype(np.float32)


_CACHE: dict[str, Loaded] = {}


def load(alias: str) -> Loaded | None:
    """The version behind `alias` (cached per version inside this process), or None."""
    mlflow = _mlflow()
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    try:
        mv = MlflowClient().get_model_version_by_alias(S.MODEL_NAME, alias)
    except MlflowException:
        return None
    if mv.version not in _CACHE:
        booster = mlflow.lightgbm.load_model(f"models:/{S.MODEL_NAME}/{mv.version}")
        meta = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/meta.json")
        _CACHE[mv.version] = Loaded(str(mv.version), booster, meta)
    return _CACHE[mv.version]


# ----------------------------------------------------------------------------------- SGD online
@dataclass
class OnlineSGD:
    sgd: SGDClassifier
    med: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    last_learned: datetime | None = None  # ts of the newest row learned from
    n_learned: int = 0
    history: list = field(
        default_factory=list
    )  # (time, n) of each update, for the dashboard

    def X(self, rows: pl.DataFrame) -> np.ndarray:
        a = rows.select(pl.col(SGD_FEATURES).cast(pl.Float64)).to_numpy()
        a = np.where(np.isnan(a), self.med, a)
        return np.clip((a - self.mu) / self.sd, -10, 10)

    def predict(self, rows: pl.DataFrame) -> np.ndarray:
        return self.sgd.predict_proba(self.X(rows))[:, 1].astype(np.float32)

    def learn(self, rows: pl.DataFrame, at: datetime) -> int:
        lab = rows.filter(pl.col("target_congested").is_not_null())
        if lab.height:
            self.sgd.partial_fit(
                self.X(lab), lab["target_congested"].cast(pl.Int8).to_numpy()
            )
            self.n_learned += lab.height
            self.history = (self.history + [(at, lab.height)])[-5000:]
        return lab.height

    def save(self) -> None:
        S.ensure_dirs()
        tmp = SGD_FILE.with_suffix(".tmp")
        joblib.dump(self, tmp)
        tmp.replace(SGD_FILE)

    @staticmethod
    def load() -> OnlineSGD | None:
        return joblib.load(SGD_FILE) if SGD_FILE.exists() else None


def warm_sgd(cutoff: datetime) -> OnlineSGD:
    """Logistic SGD warm-started on outcomes known by `cutoff` (out-of-fold profile)."""
    from bkk_traffic.features_2 import load_rows

    c = S.O["sgd"]
    w = load_rows(f"target_ts + INTERVAL 15 MINUTE <= {S.ts_literal(cutoff)}", fit=True,
                  profile_where=f"target_ts < {S.ts_literal(cutoff)}", sample_frac=float(c["warm_sample_frac"]),
                  seed=S.SEED, columns=["seg_id", "ts", "target_congested", *SGD_FEATURES])  # fmt: skip
    a = w.select(pl.col(SGD_FEATURES).cast(pl.Float64)).to_numpy()
    y = w["target_congested"].cast(pl.Int8).to_numpy()
    med = np.nanmedian(a, axis=0)
    ai = np.where(np.isnan(a), med, a)
    mu, sd = ai.mean(axis=0), ai.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Xs = np.clip((ai - mu) / sd, -10, 10)
    sgd = SGDClassifier(loss="log_loss", alpha=float(c["alpha"]), learning_rate="constant",
                        eta0=float(c["warm_eta0"]), random_state=S.SEED)  # fmt: skip
    rng = np.random.default_rng(S.SEED)
    for _ in range(3):
        order = rng.permutation(len(y))
        for i in range(0, len(y), 5000):
            b = order[i : i + 5000]
            sgd.partial_fit(Xs[b], y[b], classes=np.array([0, 1]))
    online = copy.deepcopy(sgd)
    online.set_params(eta0=float(c["online_eta0"]))
    return OnlineSGD(online, med, mu, sd)
