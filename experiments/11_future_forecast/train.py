"""Train the future-date forecaster (inputs known in advance only) and build the app artifacts.

    uv run python experiments/11_future_forecast/train.py      # ~10-20 min, RAM ~3 GB

1) evaluation model: fit on train (1 Jun - 23 Aug, out-of-fold history), early stopping + threshold on
   validation, scored once on test (7-30 Sep, history from train) next to the historical average
2) final model: every labeled row Jun - Sep, same number of rounds (+10%), for the app
3) artifacts for the app: history profile from all data, segment table, temperature by hour, meta.json
Also checks that forecast.calendar_features reproduces the gold calendar columns exactly.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast as fc

from bkk_traffic.config import load_config, project_root
from bkk_traffic.config_2 import DB_PATH
from bkk_traffic.features_2 import category_levels, load_rows
from bkk_traffic.models.evaluate import best_f1_threshold

CFG = load_config()
SEED = int(CFG["project"]["seed"])
H0, H1 = CFG["transform"]["itic"]["eval_hours"]
VAL_START, TEST_START = CFG["split"]["val"][0], CFG["split"]["test"][0]
END = "2022-10-01"
FIT_FRAC = 0.15  # ~1.8M train rows (notebooks/03: more data adds < 0.003 PR-AUC)
EVAL_FRAC = 0.5  # validation / test sample
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 500,
          "lambda_l2": 5.0, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "num_threads": 4, "seed": SEED, "verbosity": -1, "metric": "binary_logloss"}  # fmt: skip
COLS = [
    "seg_id",
    "ts",
    "target_ts",
    "target_congested",
    *[c for c in fc.FEATURES if c != "target_time"],
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def lit(day: str) -> str:
    return f"TIMESTAMP '{day}'"


def load(
    rows_where: str, fit: bool, profile_where: str, frac: float, seed: int
) -> pd.DataFrame:
    df = load_rows(
        rows_where,
        fit=fit,
        profile_where=profile_where,
        sample_frac=frac,
        seed=seed,
        columns=COLS,
    )
    return df.with_columns(pl.col(pl.Boolean).cast(pl.Float32)).to_pandas()


def eval_mask(df: pd.DataFrame) -> np.ndarray:
    h = df["target_hour"].to_numpy()
    return (h >= H0) & (h < H1)


def check_calendar(df: pd.DataFrame) -> dict:
    """Rebuild calendar columns from target_ts (+ the row's holiday / payday flags) and compare."""
    cols = list(
        dict.fromkeys(
            [
                "target_ts",
                "is_holiday",
                "is_bank_holiday",
                "is_payday",
                *fc.CALENDAR,
                "day_type",
            ]
        )
    )
    per = df.drop_duplicates("target_ts")[cols]
    out = {}
    for c in [*fc.CALENDAR, "day_type"]:
        built = [fc.calendar_features(pd.Timestamp(r.target_ts).to_pydatetime(), holiday=bool(r.is_holiday),
                                      bank_holiday=bool(r.is_bank_holiday), payday=bool(r.is_payday))[c]
                 for r in per.itertuples()]  # fmt: skip
        a = per[c].to_numpy()
        b = np.asarray(built)
        same = (
            (a == b)
            if a.dtype == object or isinstance(b[0], str)
            else np.isclose(a.astype(float), b.astype(float), atol=1e-3)
        )
        out[c] = float(np.mean(same))
    return out


def fit(
    X: pd.DataFrame,
    y: np.ndarray,
    rounds: int,
    valid: tuple[pd.DataFrame, np.ndarray] | None = None,
):
    cats = [c for c in fc.CATEGORICAL if c in X]
    dtr = lgb.Dataset(X, label=y, categorical_feature=cats, free_raw_data=False)
    if valid is None:
        return lgb.train(PARAMS, dtr, num_boost_round=rounds)
    dva = lgb.Dataset(valid[0], label=valid[1], reference=dtr)
    return lgb.train(PARAMS, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(50, verbose=False)])  # fmt: skip


def main() -> None:
    t0 = time.time()
    fc.ART.mkdir(parents=True, exist_ok=True)
    levels = {k: list(v) for k, v in category_levels().items()}

    # ---- 1) evaluation model ------------------------------------------------------------
    prof_train = f"target_ts < {lit(VAL_START)}"
    tr = load(f"target_ts < {lit(VAL_START)}", True, prof_train, FIT_FRAC, SEED)
    va = load(
        f"ts >= {lit(VAL_START)} AND target_ts < {lit(TEST_START)}",
        False,
        prof_train,
        EVAL_FRAC,
        SEED + 1,
    )
    te = load(f"ts >= {lit(TEST_START)}", False, prof_train, EVAL_FRAC, SEED + 2)
    log(f"train {len(tr):,} · valid {len(va):,} · test {len(te):,}")
    cal_check = check_calendar(te)
    log(
        "calendar rebuilt == gold: "
        + ", ".join(f"{k} {v:.3f}" for k, v in cal_check.items())
    )

    yt, yv, ye = (d["target_congested"].to_numpy().astype(int) for d in (tr, va, te))
    booster = fit(fc.to_X(tr, levels), yt, 2000, valid=(fc.to_X(va, levels), yv))
    best = booster.best_iteration or booster.current_iteration()
    pv = booster.predict(fc.to_X(va, levels), num_iteration=best)
    ev_v = eval_mask(va)
    thr, f1_val = best_f1_threshold(yv[ev_v], pv[ev_v])
    pe = booster.predict(fc.to_X(te, levels), num_iteration=best)
    ev = eval_mask(te)
    hist = te["hist_pct_congested_t60"].fillna(float(yt.mean())).to_numpy()

    def f1(y, yhat):
        tp, fp, fn = (
            int((yhat & (y == 1)).sum()),
            int((yhat & (y == 0)).sum()),
            int((~yhat & (y == 1)).sum()),
        )
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

    metrics = {
        "test_rows": int(ev.sum()), "test_jam_rate": float(ye[ev].mean()),
        "future_model": {"pr_auc": float(average_precision_score(ye[ev], pe[ev])),
                         "roc_auc": float(roc_auc_score(ye[ev], pe[ev])), "f1": f1(ye[ev], pe[ev] >= thr),
                         "brier": float(np.mean((pe[ev] - ye[ev]) ** 2))},
        "historical_average": {"pr_auc": float(average_precision_score(ye[ev], hist[ev])),
                               "roc_auc": float(roc_auc_score(ye[ev], hist[ev]))},
        "reference_1h_model_pr_auc": 0.683,     # benchmark: LightGBM + XGBoost with the current road state
    }  # fmt: skip
    log(f"test (06-22) PR-AUC future model {metrics['future_model']['pr_auc']:.3f} · "
        f"historical average {metrics['historical_average']['pr_auc']:.3f} · F1 {metrics['future_model']['f1']:.3f}")  # fmt: skip
    booster.save_model(str(fc.ART / "model_eval.txt"), num_iteration=best)
    imp = pd.Series(
        booster.feature_importance("gain", iteration=best), index=fc.FEATURES
    )
    del tr, va, te
    # ---- 2) final model on every labeled row -------------------------------------------
    prof_all = f"target_ts < {lit(END)}"
    al = load(f"target_ts < {lit(END)}", True, prof_all, FIT_FRAC, SEED + 3)
    rounds = int(best * 1.1)
    final = fit(
        fc.to_X(al, levels), al["target_congested"].to_numpy().astype(int), rounds
    )
    final.save_model(str(fc.ART / "model_final.txt"))
    log(f"final model: {len(al):,} rows, {rounds} rounds")
    del al

    # ---- 3) app artifacts --------------------------------------------------------------
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("SET enable_progress_bar = false")
    T = "gold.ml_features_15m"
    con.execute(f"""COPY (
        SELECT seg_id, target_hour AS h, target_minute AS m, day_type,
               CASE WHEN count(*) >= 2 THEN avg(target_congested::INT) END::FLOAT AS hist_pct_congested_t60,
               CASE WHEN count(*) >= 2 THEN avg(target_ratio) END::FLOAT AS hist_avg_ratio_t60,
               CASE WHEN count(*) >= 2 THEN avg(target_speed_kmh) END::FLOAT AS hist_avg_speed_t60
        FROM {T} WHERE target_congested IS NOT NULL GROUP BY ALL
    ) TO '{(fc.ART / "profile.parquet").as_posix()}' (FORMAT parquet)""")  # fmt: skip
    seg = con.execute(f"""SELECT seg_id, {", ".join(f"any_value({c}) AS {c}" for c in
                          [*fc.STATIC, "inbound_outbound", "district", "weather_point"])}
                          FROM {T} GROUP BY seg_id""").df()  # fmt: skip
    names_db = project_root() / "data" / "duck" / "bkk_traffic.duckdb"
    try:
        con.execute(f"ATTACH '{names_db.as_posix()}' AS names (READ_ONLY)")
        seg = seg.merge(con.execute("SELECT seg_id, road_name_th, from_place_th, to_place_th "
                                    "FROM names.silver.dim_segment").df(), on="seg_id", how="left")  # fmt: skip
    except duckdb.Error as e:
        log(f"no road names ({e})")
    seg["road_name_th"] = seg.get("road_name_th", seg["seg_id"]).fillna(seg["seg_id"])
    seg.to_parquet(fc.ART / "segments.parquet", index=False)
    temp = con.execute(
        f"SELECT target_hour AS h, avg(temp_c) AS t FROM {T} GROUP BY 1"
    ).df()
    con.close()

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"), "data": f"2022-06-01 .. {END} (exclusive)",
        "features": fc.FEATURES, "categorical": fc.CATEGORICAL, "levels": levels, "threshold": float(thr),
        "threshold_f1_valid": float(f1_val), "best_iteration_eval": int(best), "rounds_final": rounds,
        "metrics": metrics, "calendar_check": cal_check,
        "temp_by_hour": {int(r.h): round(float(r.t), 1) for r in temp.itertuples()},
        "importance": {k: float(v / imp.sum()) for k, v in imp.sort_values(ascending=False).items()},
        "runtime_seconds": round(time.time() - t0, 1),
    }  # fmt: skip
    (fc.ART / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"done ({(time.time() - t0) / 60:.1f} min) -> {fc.ART}")


if __name__ == "__main__":
    main()
