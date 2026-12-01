"""Shared code for the hypothesis notebooks in experiments/hypotheses/H*/.

Two kinds of analysis (methodology section 0):

    (P) predictive   train LightGBM variants with / without a feature group, predict the full
                     val + test splits, compare test metrics with a paired day-block bootstrap
    (E) explanatory  fixed-effects regressions / event studies on the observed 15-min ratios
                     (silver/itic_seg15), standard errors clustered by day or district

Everything reuses the project code: gold feature groups, dataset dtypes, evaluate.best_f1_threshold,
and the LightGBM model class from experiments/lightgbm/train.py, so numbers match the other experiments.

Extra features that are NOT in data/gold (added here at load time, both leak-free):
    traffy_hourly        Traffy Fondue reports of the segment's district whose available_time is
                         <= issue_time, summed over the last 1 / 3 / 6 hours
    rain_target_oracle   rain in the hour of the TARGET slot: unknown at issue time, used only for the
                         H2 "if rain were forecast perfectly" upper bound, never in a headline model
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats
from sklearn.metrics import average_precision_score

from bkk_traffic.config import load_config, path, project_root
from bkk_traffic.features.gold import FEATURE_GROUPS
from bkk_traffic.models.dataset import CATEGORICAL
from bkk_traffic.models.evaluate import best_f1_threshold

ROOT = project_root()
CFG = load_config()
SEED = int(CFG["project"]["seed"])
HYP_DIR = ROOT / "experiments" / "hypotheses"
KEYS = ["from_loc", "to_loc", "from_dir"]
THR = float(CFG["target"]["congestion_threshold"])
EVAL_HOURS = tuple(CFG["transform"]["itic"]["eval_hours"])
PEAK_HOURS = list(CFG["evaluate"]["peak_hours"])
RAIN_MM = float(CFG["evaluate"]["rain_mm"])
RATIO_CAP = (
    1.5  # (E) analyses: cap observed ratio so a few implausible speeds do not drive OLS
)

TRAFFY_HOURLY = [
    "traffy_flood_1h",
    "traffy_flood_3h",
    "traffy_flood_6h",
    "traffy_traffic_1h",
    "traffy_traffic_3h",
]
ORACLE_RAIN = ["rain_target_oracle"]
GROUPS: dict[str, list[str]] = {**FEATURE_GROUPS, "traffy_hourly": TRAFFY_HOURLY}

LABELS = ["y_ratio", "y_congested", "is_onset"]
# kept next to the predictions so every notebook can slice the test set
EVAL_COLS = [
    "from_loc",
    "to_loc",
    "from_dir",
    "ts",
    "target_ts",
    "adm2_pcode",
    "weather_point",
    "y_ratio",
    "y_congested",
    "is_onset",
    "y_n_snaps",
    "ratio_lag0",
    "last_ratio",
    "hist_ratio",
    "rain_1h",
    "down1_n",
    "up1_n",
    "target_hour",
    "is_working_day",
    "is_weekend",
    "is_friday",
    "is_holiday",
    "is_payday",
    "is_day_before_off",
]
STR_COLS = {"from_dir", "split", "adm2_pcode", "weather_point", *CATEGORICAL}

# ---------------------------------------------------------------- palette / plots
BLUE, ORANGE, AQUA, RED, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#6250d6"
INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#f0efec"


def setup_plots() -> None:
    """Thai-capable font (DejaVu has no Thai glyphs) + quiet chart chrome."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in ["Leelawadee UI", "Tahoma", "Noto Sans Thai", "TH Sarabun New", "Garuda"]:
        if f in names:
            plt.rcParams["font.family"] = [
                f,
                "DejaVu Sans",
            ]  # DejaVu = fallback for Δ, θ, −
            break
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRID,
            "axes.titlelocation": "left",
            "axes.titlesize": 11,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "figure.dpi": 110,
        }
    )


def out_dir(hyp_folder: str, smoke: bool = False) -> Path:
    d = (
        HYP_DIR
        / hyp_folder
        / "outputs"
        / (datetime.now().strftime("%Y%m%d-%H%M%S") + ("-smoke" if smoke else ""))
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def features(
    groups: list[str] | None = None, drop: list[str] | None = None
) -> list[str]:
    groups = groups or list(GROUPS)
    unknown = (set(groups) | set(drop or [])) - set(GROUPS)
    if unknown:
        raise KeyError(f"unknown groups {sorted(unknown)}; known: {list(GROUPS)}")
    return [c for g in groups if g not in set(drop or []) for c in GROUPS[g]]


# ---------------------------------------------------------------- DuckDB + gold loading
def connect(threads: int = 4, memory: str = "3GB") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET threads = {threads}")
    con.execute(f"SET memory_limit = '{memory}'")
    tmp = ROOT / "data" / ".duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    _prepare(con)
    return con


def _p(p: Path) -> str:
    return p.as_posix()


SEG15 = _p(path("silver") / "itic_seg15") + "/date=*/part.parquet"
GOLD_DIR = path("gold") / "itic_features"
FF = _p(path("gold") / "_artifacts" / "freeflow.parquet")
SEGS = _p(path("silver") / "itic_segments.parquet")
GRAPH = _p(path("silver") / "itic_segment_graph.parquet")
CAL = _p(path("bronze") / "reference" / "calendar_team" / "part.parquet")
WX = _p(path("bronze") / "reference" / "weather" / "part.parquet")
TRAFFY_STATIC = _p(
    path("bronze") / "reference" / "traffy_district_static" / "part.parquet"
)
TRAFFY_HOURLY_CSV = _p(ROOT / "data" / "raw" / "traffy_district_hourly.csv")
DIM_DISTRICT_CSV = _p(ROOT / "data" / "raw" / "dim_district.csv")


def _prepare(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE wxr AS SELECT point, time, precipitation FROM read_parquet('{WX}')"
    )
    # Traffy hourly: a report hour [ts, ts+1h) becomes known at available_time = ts + 1h
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE traffy_h AS
        SELECT 'TH' || d.dcode AS adm2_pcode,
               (t.available_time AT TIME ZONE 'Asia/Bangkok') AS avail,
               t.n_flood, t.n_traffic
        FROM read_csv('{TRAFFY_HOURLY_CSV}') t JOIN read_csv('{DIM_DISTRICT_CSV}') d USING (district)
    """)
    p0, p1 = CFG["period"]["start"], CFG["period"]["end"]
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE traffy_feat AS
        WITH grid AS (
            SELECT d.adm2_pcode, r.range AS issue_time
            FROM (SELECT DISTINCT adm2_pcode FROM traffy_h) d,
                 range(TIMESTAMP '{p0}', TIMESTAMP '{p1}' + INTERVAL 2 DAY, INTERVAL 15 MINUTE) r
        )
        SELECT g.adm2_pcode, g.issue_time,
               coalesce(sum(h.n_flood)   FILTER (WHERE h.avail > g.issue_time - INTERVAL 1 HOUR), 0)::SMALLINT AS traffy_flood_1h,
               coalesce(sum(h.n_flood)   FILTER (WHERE h.avail > g.issue_time - INTERVAL 3 HOUR), 0)::SMALLINT AS traffy_flood_3h,
               coalesce(sum(h.n_flood), 0)::SMALLINT                                                       AS traffy_flood_6h,
               coalesce(sum(h.n_traffic) FILTER (WHERE h.avail > g.issue_time - INTERVAL 1 HOUR), 0)::SMALLINT AS traffy_traffic_1h,
               coalesce(sum(h.n_traffic) FILTER (WHERE h.avail > g.issue_time - INTERVAL 3 HOUR), 0)::SMALLINT AS traffy_traffic_3h
        FROM grid g LEFT JOIN traffy_h h
          ON h.adm2_pcode = g.adm2_pcode AND h.avail <= g.issue_time AND h.avail > g.issue_time - INTERVAL 6 HOUR
        GROUP BY ALL
    """)


def _select(cols: list[str]) -> str:
    out = []
    for c in dict.fromkeys(cols):
        if c in TRAFFY_HOURLY:
            out.append(f"coalesce(t.{c}, 0) AS {c}")
        elif c == "rain_target_oracle":
            out.append("w.precipitation AS rain_target_oracle")
        else:
            out.append(f'g."{c}"')
    return ", ".join(out)


def _from(src: str) -> str:
    # weather time label = end of hour, so the hour containing target_ts is trunc(target_ts) + 1h
    return (
        f"{src} g "
        "LEFT JOIN traffy_feat t ON t.adm2_pcode = g.adm2_pcode AND t.issue_time = g.issue_time "
        "LEFT JOIN wxr w ON w.point = g.weather_point AND w.time = date_trunc('hour', g.target_ts) + INTERVAL 1 HOUR"
    )


def to_frame(df: pd.DataFrame) -> pd.DataFrame:
    """float32 numbers, bool (with NULL) -> float32 0/1/NaN, strings -> category."""
    for c in df.columns:
        s = df[c]
        if c in STR_COLS:
            df[c] = s.astype("category")
        elif c in ("from_loc", "to_loc") or pd.api.types.is_datetime64_any_dtype(s):
            continue
        elif pd.api.types.is_bool_dtype(s) or s.dtype == object:
            df[c] = s.map({True: 1.0, False: 0.0}).astype(np.float32)
        elif pd.api.types.is_numeric_dtype(s):
            df[c] = s.astype(np.float32)
    return df


def _gold_all() -> str:
    if not any(GOLD_DIR.glob("date=*/part.parquet")):
        raise FileNotFoundError(
            "data/gold/itic_features not found (run features.gold first)"
        )
    return (
        f"read_parquet('{_p(GOLD_DIR)}/date=*/part.parquet', hive_partitioning = false)"
    )


def load_sample(
    split: str,
    cols: list[str],
    n_rows: int | None,
    seed: int = SEED,
    con: duckdb.DuckDBPyConnection | None = None,
    where: str | None = None,
) -> pd.DataFrame:
    """Deterministic hash sample (same rule as bkk_traffic.models.dataset.load_split).

    `where`: extra SQL condition on gold alias g, e.g. "g.ts < DATE '2022-08-31'" (n_rows counts after it).
    """
    own = con is None
    con = con or connect()
    cond = f"g.split = '{split}'" + (f" AND ({where})" if where else "")
    if n_rows:
        n = con.execute(
            f"SELECT count(*) FROM {_gold_all()} g WHERE {cond}"
        ).fetchone()[0]
        if n_rows < n:
            cond += f" AND (hash(g.from_loc, g.to_loc, g.from_dir, g.ts, {int(seed)}) % 1000000) < {int(n_rows / n * 1_000_000)}"
    df = con.execute(
        f"SELECT {_select(cols)} FROM {_from(_gold_all())} WHERE {cond}"
    ).df()
    if own:
        con.close()
    return to_frame(df)


def iter_days(
    split: str,
    cols: list[str],
    max_days: int | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
):
    own = con is None
    con = con or connect()
    done = 0
    for f in sorted(GOLD_DIR.glob("date=*/part.parquet")):
        src = _from(f"read_parquet('{_p(f)}')")
        df = con.execute(
            f"SELECT {_select(cols)} FROM {src} WHERE g.split = '{split}' "
            "ORDER BY g.from_loc, g.to_loc, g.from_dir, g.ts"
        ).df()  # fixed row order across calls
        if df.empty:
            continue
        yield to_frame(df)
        done += 1
        if max_days and done >= max_days:
            break
    if own:
        con.close()


# ---------------------------------------------------------------- (P) train + predict
def _lightgbm_class():
    f = ROOT / "experiments" / "lightgbm" / "train.py"
    spec = importlib.util.spec_from_file_location("exp_lightgbm_train", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LightGBMModel


LGB_PARAMS = {  # = defaults of experiments/lightgbm/train.py
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "num_threads": 0,
}


def _baseline_ratio(df: pd.DataFrame, kind: str, fallback: float) -> np.ndarray:
    if kind == "B0":
        v = df["ratio_lag0"].to_numpy(np.float64)
        for c in ("last_ratio", "hist_ratio"):
            v = np.where(np.isnan(v), df[c].to_numpy(np.float64), v)
    else:
        v = df["hist_ratio"].to_numpy(np.float64)
    return np.where(np.isnan(v), fallback, v)


@dataclass
class Result:
    test: pd.DataFrame  # EVAL_COLS + one score column per model (eval hours only)
    thresholds: dict[
        str, float
    ]  # score column -> threshold chosen on full val (max F1)
    fit: dict[str, dict] = field(default_factory=dict)
    models: dict[str, object] = field(default_factory=dict)
    variants: dict[str, list[str]] = field(default_factory=dict)


def score_col(variant: str, seed: int) -> str:
    return f"s:{variant}:{seed}"


def train_and_predict(
    variants: dict[str, list[str]],
    seeds: dict[str, list[int]],
    train: pd.DataFrame,
    tune: pd.DataFrame,
    load_cols: list[str],
    rounds: int = 3000,
    early_stop: int = 100,
    max_eval_days: int | None = None,
    baselines: bool = True,
    objective: str = "regression",
    make_model=None,
) -> Result:
    """Fit every (variant, seed), choose each threshold on the FULL val split, score the full test split.

    Score convention: higher = more likely congested (ratio models: score = -predicted ratio).
    make_model: optional callable(variant) -> model with .task / .fit(train, tune, feats, seed) / .predict(df);
                default = LightGBMModel(objective, LGB_PARAMS, rounds, early_stop).
    """
    LightGBMModel = _lightgbm_class()
    models, fit = {}, {}
    t0 = time.time()
    for v, feats in variants.items():
        for s in seeds[v]:
            m = (
                make_model(v)
                if make_model
                else LightGBMModel(objective, LGB_PARAMS, rounds, early_stop)
            )
            t = time.time()
            info = m.fit(train, tune, feats, s)
            col = score_col(v, s)
            models[col] = m
            fit[col] = {
                **info,
                "n_features": len(feats),
                "fit_seconds": round(time.time() - t, 1),
            }
            print(
                f"fit {col:<34} {len(feats):>3} feats  best_iter={info.get('best_iteration')}  {fit[col]['fit_seconds']} s"
            )
    fallback = float(train["y_ratio"].mean())
    if baselines:
        fit["s:B0:0"] = fit["s:B1:0"] = {"fallback": fallback}

    def score_day(day: pd.DataFrame) -> dict[str, np.ndarray]:
        out = {}
        for col, m in models.items():
            p = np.asarray(m.predict(day), dtype=np.float64)
            out[col] = (p if m.task == "congested" else -np.clip(p, 0.0, 2.0)).astype(
                np.float32
            )
        if baselines:
            for b in ("B0", "B1"):
                out[f"s:{b}:0"] = (-_baseline_ratio(day, b, fallback)).astype(
                    np.float32
                )
        return out

    con = connect()
    # ---- val: thresholds
    y_val, s_val = [], {}
    for day in iter_days("val", load_cols, max_days=max_eval_days, con=con):
        y_val.append(day["y_congested"].to_numpy() == 1)
        for k, v in score_day(day).items():
            s_val.setdefault(k, []).append(v)
    y_val = np.concatenate(y_val)
    thresholds = {
        k: best_f1_threshold(y_val, np.concatenate(v))[0] for k, v in s_val.items()
    }
    print(f"val: {len(y_val):,} rows -> thresholds  ({time.time() - t0:.0f} s)")
    del s_val, y_val
    # ---- test: keep eval-hour rows only
    h0, h1 = EVAL_HOURS
    frames, scores = [], {}
    for day in iter_days("test", load_cols, max_days=max_eval_days, con=con):
        keep = (
            (day["target_ts"].dt.hour >= h0) & (day["target_ts"].dt.hour < h1)
        ).to_numpy()
        sc = score_day(day)
        frames.append(
            day.loc[keep, [c for c in EVAL_COLS if c in day.columns]].reset_index(
                drop=True
            )
        )
        for k, v in sc.items():
            scores.setdefault(k, []).append(v[keep])
    con.close()
    test = pd.concat(frames, ignore_index=True)
    for k, v in scores.items():
        test[k] = np.concatenate(v)
    print(
        f"test: {len(test):,} rows (target {h0:02d}-{h1:02d} h)  ({time.time() - t0:.0f} s)"
    )
    return Result(
        test=test, thresholds=thresholds, fit=fit, models=models, variants=variants
    )


def save_result(res: Result, d: Path, meta: dict, save_models: bool = False) -> None:
    res.test.to_parquet(d / "test_predictions.parquet", index=False)
    (d / "thresholds.json").write_text(
        json.dumps(res.thresholds, indent=2), encoding="utf-8"
    )
    meta = {**meta, "variants": res.variants, "fit": res.fit, "eval_hours": EVAL_HOURS}
    (d / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    if save_models:
        import joblib

        (d / "models").mkdir(exist_ok=True)
        for k, m in res.models.items():
            joblib.dump(m, d / "models" / f"{k.replace(':', '_')}.joblib")
    print("saved ->", d)


def load_h1(allow_smoke: bool = False) -> tuple[pd.DataFrame, dict, dict, Path]:
    """Latest H1 run: (test predictions, thresholds, meta, folder)."""
    runs = sorted(
        (HYP_DIR / "H1_feature_value" / "outputs").glob("*/test_predictions.parquet")
    )
    if not allow_smoke:
        runs = [r for r in runs if not r.parent.name.endswith("-smoke")]
    if not runs:
        raise FileNotFoundError(
            "no H1 run found: run H1_feature_value/H1_feature_value.ipynb first"
        )
    d = runs[-1].parent
    test = pd.read_parquet(d / "test_predictions.parquet")
    thr = json.loads((d / "thresholds.json").read_text(encoding="utf-8"))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    print(
        f"H1 run: {d.name}  ({len(test):,} test rows, {len([c for c in test if c.startswith('s:')])} score columns)"
    )
    return test, thr, meta, d


def preds(
    thresholds: dict, variant: str, seeds: list[int] | None = None
) -> list[tuple[str, float]]:
    """[(score column, threshold)] of one variant, all seeds unless given."""
    out = [
        (k, t)
        for k, t in thresholds.items()
        if k.split(":")[1] == variant
        and (seeds is None or int(k.split(":")[2]) in seeds)
    ]
    if not out:
        raise KeyError(f"no score column for variant {variant!r} seeds={seeds}")
    return sorted(out)


# ---------------------------------------------------------------- paired day-block bootstrap
def _metric(c: np.ndarray, metric: str) -> np.ndarray:
    tp, fp, fn, ton, non = (c[..., i] for i in range(5))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "f1": 2 * tp / (2 * tp + fp + fn),
            "precision": tp / (tp + fp),
            "recall": tp / (tp + fn),
            "recall_onset": ton / non,
        }[metric]


class DayBoot:
    """Resample test DAYS with replacement; every call reuses the same resamples, so differences are paired.

    Rows within a day are strongly correlated, so a row bootstrap would give far too narrow intervals.
    """

    def __init__(self, df: pd.DataFrame, n_boot: int = 2000, seed: int = SEED):
        self.df = df
        self.day, self.days = pd.factorize(df["ts"].dt.normalize())
        self.D = len(self.days)
        self.idx = np.random.default_rng(seed).integers(0, self.D, (n_boot, self.D))
        self.y = df["y_congested"].to_numpy() == 1
        self.onset = df["is_onset"].to_numpy() == 1

    def _counts(self, yhat: np.ndarray, mask: np.ndarray) -> np.ndarray:
        d, y, on = self.day[mask], self.y[mask], self.onset[mask]
        yh = yhat[mask]
        bc = lambda v: np.bincount(d, weights=v.astype(np.float64), minlength=self.D)
        return np.stack(
            [bc(y & yh), bc(~y & yh), bc(y & ~yh), bc(on & yh), bc(on)], axis=1
        )

    def metric(
        self, pred: list[tuple[str, float]], mask=None, metric: str = "f1"
    ) -> tuple[float, np.ndarray]:
        """(point estimate, bootstrap replicates); several seeds -> averaged within each replicate."""
        mask = np.ones(len(self.df), bool) if mask is None else np.asarray(mask, bool)
        pts, reps = [], []
        for col, thr in pred:
            c = self._counts(self.df[col].to_numpy() >= thr, mask)
            pts.append(float(_metric(c.sum(0), metric)))
            reps.append(_metric(c[self.idx].sum(1), metric))
        return float(np.mean(pts)), np.nanmean(np.stack(reps), axis=0)

    def mae(self, cols: list[str], mask=None) -> tuple[float, np.ndarray]:
        """MAE of the predicted ratio (= -score of a ratio model) vs y_ratio; seeds averaged per replicate."""
        mask = np.ones(len(self.df), bool) if mask is None else np.asarray(mask, bool)
        y = self.df["y_ratio"].to_numpy(np.float64)
        pts, reps = [], []
        for col in cols:
            err = np.abs(-self.df[col].to_numpy(np.float64) - y)
            ok = mask & ~np.isnan(err)
            s = np.bincount(self.day[ok], weights=err[ok], minlength=self.D)
            n = np.bincount(self.day[ok], minlength=self.D).astype(np.float64)
            pts.append(s.sum() / n.sum())
            reps.append(s[self.idx].sum(1) / n[self.idx].sum(1))
        return float(np.mean(pts)), np.mean(np.stack(reps), axis=0)

    def n_days(self, mask) -> int:
        return len(np.unique(self.day[np.asarray(mask, bool)]))


def contrast(
    a: tuple[float, np.ndarray], b: tuple[float, np.ndarray], label: str = ""
) -> dict:
    """a - b with a 95% percentile interval and a two-sided bootstrap p-value."""
    d = a[1] - b[1]
    d = d[~np.isnan(d)]
    p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
    return {
        "contrast": label,
        "a": a[0],
        "b": b[0],
        "diff": a[0] - b[0],
        "ci_lo": float(np.quantile(d, 0.025)),
        "ci_hi": float(np.quantile(d, 0.975)),
        "p_boot": p,
    }


def ap_boot(
    df: pd.DataFrame, cols: list[str], mask, n_boot: int = 200, seed: int = SEED
) -> dict:
    """Average precision (PR-AUC) of several score columns on `mask`, day-block bootstrap (paired)."""
    sub = df.loc[np.asarray(mask, bool)]
    y = sub["y_congested"].to_numpy() == 1
    day, _ = pd.factorize(sub["ts"].dt.normalize())
    rows = [np.flatnonzero(day == i) for i in range(day.max() + 1)]
    rng = np.random.default_rng(seed)
    out = {
        c: {"point": float(average_precision_score(y, sub[c].to_numpy())), "reps": []}
        for c in cols
    }
    for _ in range(n_boot):
        ix = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        for c in cols:
            out[c]["reps"].append(average_precision_score(y[ix], sub[c].to_numpy()[ix]))
    for c in cols:
        out[c]["reps"] = np.asarray(out[c]["reps"])
    return out


def holm(p: list[float]) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------- (E) observed data + FE regression
def load_obs(
    hours: list[int] | None = None,
    sample_segments: float = 1.0,
    rain_lags: int = 3,
    seed: int = SEED,
    con: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Observed 15-min slots of the target segments with calendar, rain (hour of the slot + lags) and district.

    sample_segments < 1 keeps a deterministic hash sample of SEGMENTS (whole time series per segment).
    rain_{k}h_lag = rain in the k-th hour before the slot's hour (weather label = end of hour).
    """
    own = con is None
    con = con or connect()
    hcond = f"hour(s.ts) IN ({', '.join(map(str, hours))})" if hours else "TRUE"
    scond = (
        f"(hash(s.from_loc, s.to_loc, s.from_dir, {int(seed)}) % 1000) < {int(sample_segments * 1000)}"
        if sample_segments < 1
        else "TRUE"
    )
    lag_sel = ", ".join(
        f"w{k}.precipitation AS rain_{k}h_lag" if k else "w0.precipitation AS rain_mm"
        for k in range(rain_lags + 1)
    )
    lag_join = "\n".join(
        f"LEFT JOIN wxr w{k} ON w{k}.point = g.weather_point "
        f"AND w{k}.time = date_trunc('hour', s.ts) + INTERVAL '{1 - k} hours'"
        for k in range(rain_lags + 1)
    )
    df = con.execute(f"""
        SELECT s.from_loc, s.to_loc, s.from_dir, s.ts, s.ts::DATE AS date, hour(s.ts) AS hour,
               (hour(s.ts) * 4 + minute(s.ts) // 15)::SMALLINT AS slot, isodow(s.ts)::TINYINT AS dow,
               least(s.speed / f.ff_speed, {RATIO_CAP})::REAL AS ratio,
               (s.speed / f.ff_speed < {THR})::TINYINT AS congested, s.n_snaps,
               g.adm2_pcode, g.weather_point, g.road_class,
               c.day_type, c.is_working_day::TINYINT AS is_working_day, c.is_weekend::TINYINT AS is_weekend,
               c.is_friday::TINYINT AS is_friday, c.is_holiday::TINYINT AS is_holiday,
               c.is_bank_holiday::TINYINT AS is_bank_holiday, c.is_payday::TINYINT AS is_payday,
               c.is_gov_payday::TINYINT AS is_gov_payday, c.is_payday_25::TINYINT AS is_payday_25,
               (c.is_working_day AND NOT coalesce(c2.is_working_day, TRUE))::TINYINT AS is_day_before_off,
               {lag_sel}
        FROM read_parquet('{SEG15}', hive_partitioning = false) s
        JOIN read_parquet('{FF}') f USING (from_loc, to_loc, from_dir)
        JOIN read_parquet('{SEGS}') g USING (from_loc, to_loc, from_dir)
        JOIN read_parquet('{CAL}') c ON c.date = s.ts::DATE
        LEFT JOIN read_parquet('{CAL}') c2 ON c2.date = s.ts::DATE + 1
        {lag_join}
        WHERE g.is_target AND {hcond} AND {scond}
    """).df()
    if own:
        con.close()
    for c in ("from_dir", "adm2_pcode", "weather_point", "road_class", "day_type"):
        df[c] = df[c].astype("category")
    return df


def fe_codes(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return df.groupby(cols, sort=False, observed=True).ngroup().to_numpy()


def demean(
    df: pd.DataFrame,
    cols: list[str],
    fes: list[list[str]],
    max_iter: int = 50,
    tol: float = 1e-7,
) -> pd.DataFrame:
    """Within transformation for one or more fixed effects (alternating projections when > 1)."""
    codes = [fe_codes(df, f) for f in fes]
    counts = [np.bincount(c) for c in codes]
    out = {}
    for col in cols:
        v = df[col].to_numpy(np.float64).copy()
        for _ in range(max_iter if len(codes) > 1 else 1):
            prev = v.copy() if len(codes) > 1 else None
            for c, n in zip(codes, counts):
                v -= (np.bincount(c, weights=v, minlength=len(n)) / np.maximum(n, 1))[c]
            if prev is not None and np.max(np.abs(v - prev)) < tol:
                break
        out[col] = v
    return pd.DataFrame(out, index=df.index)


def ols_cluster(
    y: np.ndarray, X: np.ndarray, cluster: np.ndarray, names: list[str]
) -> pd.DataFrame:
    """OLS with CR1 cluster-robust SE; t-distribution with G-1 df (few clusters -> honest p-values)."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    g, _ = pd.factorize(cluster)
    G = int(g.max()) + 1
    S = np.column_stack(
        [np.bincount(g, weights=X[:, j] * e, minlength=G) for j in range(k)]
    )
    V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / (G - 1)) * ((n - 1) / max(n - k, 1))
    se = np.sqrt(np.diag(V))
    t = b / se
    q = stats.t.ppf(0.975, G - 1)
    return pd.DataFrame(
        {
            "coef": b,
            "se": se,
            "t": t,
            "p": 2 * stats.t.sf(np.abs(t), G - 1),
            "ci_lo": b - q * se,
            "ci_hi": b + q * se,
        },
        index=names,
    ).assign(n=n, clusters=G)


def fe_ols(
    df: pd.DataFrame, y: str, x: list[str], fes: list[list[str]], cluster: str
) -> pd.DataFrame:
    d = df.dropna(subset=[y, *x])
    w = demean(d, [y, *x], fes)
    return ols_cluster(w[y].to_numpy(), w[x].to_numpy(), d[cluster].to_numpy(), x)
