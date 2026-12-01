"""One experiment loop for every model, so all results are directly comparable.

A model only has to implement the small `Model` interface below. The runner does the rest:

    1. load a deterministic train sample + a validation sample ("tune", for early stopping /
       hyper-parameters), with the same feature selection for every model
    2. model.fit(train, tune)
    3. predict the FULL val and test splits one day at a time (flat memory)
    4. choose the decision threshold on val (max F1), apply it unchanged to test
    5. write experiments/<model>/outputs/<session>/ and log to MLflow (experiment "bkk-models")

Every model is reduced to a ratio prediction (task "ratio") or P(ติด) (task "congested");
see bkk_traffic.models.evaluate for the metrics.
"""

from __future__ import annotations

import os

os.environ.setdefault(
    "MLFLOW_DISABLE_AGENT_HINT", "1"
)  # before importing mlflow: silences its startup hint

import argparse
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from bkk_traffic.config import load_config, path
from bkk_traffic.features.gold import FEATURE_GROUPS
from bkk_traffic.models import dataset, evaluate, tracking
from bkk_traffic.models.preprocess import add_derived

PRED_CLIP = (0.0, 2.0)  # predicted ratio is clipped to a plausible range
EVAL_COLS = ["y_ratio", "y_congested", "is_onset", "target_ts", "rain_1h"]
ALWAYS_LOAD = [
    "ratio_lag0",
    "last_ratio",
    "hist_ratio",
    "rain_1h",
]  # baselines + rain slice


class Model:
    """Interface every experiment implements."""

    name: str = "model"
    family: str = "other"  # baseline | linear | tree | neural
    task: str = (
        "ratio"  # "ratio": predict y_ratio · "congested": predict P(y_congested)
    )

    def fit(
        self, train: pd.DataFrame, tune: pd.DataFrame, features: list[str], seed: int
    ) -> dict:
        """Fit on `train`; `tune` (a validation sample) may be used for early stopping / grids.
        Return params + tuning info to log."""
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted ratio (task "ratio") or probability of congestion (task "congested")."""
        raise NotImplementedError

    def explain(self) -> pd.DataFrame | None:
        """Optional: coefficients / feature importances (columns: feature, value)."""
        return None


# ---------------------------------------------------------------- CLI
def base_parser(description: str, default_train_rows: int) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--train-rows", type=int, default=default_train_rows, help="train sample size"
    )
    p.add_argument(
        "--tune-rows",
        type=int,
        default=300_000,
        help="validation sample for tuning / early stopping",
    )
    p.add_argument(
        "--groups",
        default=None,
        help=f"feature groups to use (default all): {','.join(FEATURE_GROUPS)}",
    )
    p.add_argument(
        "--drop-groups", default=None, help="feature groups to drop (ablation)"
    )
    p.add_argument(
        "--max-eval-days",
        type=int,
        default=None,
        help="smoke test: evaluate only N days per split",
    )
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--experiment", default="bkk-models", help="MLflow experiment name")
    p.add_argument(
        "--tag",
        default="",
        help="free text saved with the run (e.g. 'ablation-no-rain')",
    )
    return p


# ---------------------------------------------------------------- run
def run(models: list[Model], args: argparse.Namespace, out_root: Path) -> pd.DataFrame:
    t0 = time.time()
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    features = dataset.features_for(
        args.groups.split(",") if args.groups else None,
        args.drop_groups.split(",") if args.drop_groups else None,
    )
    load_cols = list(
        dict.fromkeys(dataset.EVAL_META + dataset.LABELS + ALWAYS_LOAD + features)
    )
    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = out_root / "outputs" / session
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [m.name for m in models]
    print(
        f"[{session}] models={names}  features={len(features)}  train_rows={args.train_rows:,}"
    )

    # ---- 1. data
    train = add_derived(
        dataset.load_split("train", load_cols, sample_rows=args.train_rows, seed=seed)
    )
    tune = add_derived(
        dataset.load_split("val", load_cols, sample_rows=args.tune_rows, seed=seed + 1)
    )
    print(
        f"loaded train {len(train):,} / tune {len(tune):,} rows  ({time.time() - t0:.0f} s)"
    )

    # ---- 2. fit
    fit_info = {}
    for m in models:
        t = time.time()
        fit_info[m.name] = {
            **(m.fit(train, tune, features, seed) or {}),
            "fit_seconds": round(time.time() - t, 1),
        }
        print(
            f"fitted {m.name} ({fit_info[m.name]['fit_seconds']} s)  {_short(fit_info[m.name])}"
        )
    del train, tune

    # ---- 3. predict full val / test day by day
    preds = {s: {m.name: [] for m in models} for s in ("val", "test")}
    base = {"val": [], "test": []}
    for split in ("val", "test"):
        for day in dataset.iter_days(split, load_cols, max_days=args.max_eval_days):
            day = add_derived(day)
            base[split].append(day[EVAL_COLS])
            for m in models:
                v = np.asarray(m.predict(day), dtype=np.float64)
                if m.task == "ratio":
                    v = np.clip(v, *PRED_CLIP)
                preds[split][m.name].append(v.astype(np.float32))
        print(
            f"predicted {split}: {sum(len(b) for b in base[split]):,} rows  ({time.time() - t0:.0f} s)"
        )
    frames = {s: pd.concat(base[s], ignore_index=True) for s in base}

    # ---- 4. threshold on val, metrics on val + test
    results, summary = {}, []
    for m in models:
        per = {}
        for s in ("val", "test"):
            v = np.concatenate(preds[s][m.name])
            is_clf = m.task == "congested"
            per[s] = frames[s].assign(
                pred_ratio=np.nan if is_clf else v, score=v if is_clf else -v
            )
        thr, _ = evaluate.best_f1_threshold(
            per["val"].y_congested == 1, per["val"].score
        )
        met = {
            **evaluate.evaluate(per["val"], thr, "val_"),
            **evaluate.evaluate(per["test"], thr, "test_"),
        }
        met["threshold"] = thr if m.task == "congested" else -thr
        results[m.name] = {
            "metrics": met,
            "by_hour": evaluate.by_hour(per["test"], thr),
        }
        summary.append(
            {
                "model": m.name,
                "family": m.family,
                "task": m.task,
                "threshold": round(met["threshold"], 4),
                **{k: met.get(k) for k in SUMMARY_METRICS},
                "fit_seconds": fit_info[m.name]["fit_seconds"],
            }
        )
    summary_df = pd.DataFrame(summary)

    # ---- 5. save + MLflow
    meta = {
        "session": session,
        "models": names,
        "seed": seed,
        "split": cfg["split"],
        "train_rows": args.train_rows,
        "tune_rows": args.tune_rows,
        "groups": args.groups or "all",
        "drop_groups": args.drop_groups or "",
        "tag": args.tag,
        "features": features,
        "max_eval_days": args.max_eval_days,
        "git_commit": tracking.git_commit(),
        "gold_artifacts_built_at": json.loads(
            (path("gold") / "_artifacts" / "artifacts.json").read_text(encoding="utf-8")
        ).get("built_at"),
        "fit": fit_info,
    }
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    for m in models:
        r = results[m.name]
        (out_dir / f"{m.name}_metrics.json").write_text(
            json.dumps(r["metrics"], indent=2), encoding="utf-8"
        )
        r["by_hour"].to_csv(out_dir / f"{m.name}_test_by_hour.csv", index=False)
        exp = m.explain()
        if exp is not None:
            exp.to_csv(out_dir / f"{m.name}_explain.csv", index=False)

    if not args.no_mlflow:
        uri = tracking.setup(args.experiment)
        for m in models:
            with mlflow.start_run(run_name=f"{m.name}-{session}"):
                mlflow.set_tags(
                    {
                        "model": m.name,
                        "family": m.family,
                        "task": m.task,
                        "session": session,
                        "git_commit": meta["git_commit"] or "",
                        "tag": args.tag,
                    }
                )
                params = {
                    "train_rows": args.train_rows,
                    "tune_rows": args.tune_rows,
                    "seed": seed,
                    "n_features": len(features),
                    "groups": meta["groups"],
                    "drop_groups": meta["drop_groups"],
                }
                params.update(
                    {k: v for k, v in fit_info[m.name].items() if np.isscalar(v)}
                )
                mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
                mlflow.log_metrics(
                    {
                        k: float(v)
                        for k, v in results[m.name]["metrics"].items()
                        if pd.notna(v)
                    }
                )
                for f in out_dir.glob(f"{m.name}_*"):
                    mlflow.log_artifact(str(f))
                mlflow.log_artifact(str(out_dir / "meta.json"))
                if m.family != "baseline":
                    with tempfile.TemporaryDirectory() as td:
                        joblib.dump(m, Path(td) / f"{m.name}.joblib")
                        mlflow.log_artifact(str(Path(td) / f"{m.name}.joblib"))
        print(f"MLflow: {uri}  (experiment '{args.experiment}')")

    pd.set_option("display.width", 220)
    print(
        "\n"
        + summary_df.drop(columns=["family", "task"]).round(4).to_string(index=False)
    )
    print(f"\noutputs -> {out_dir}  ({time.time() - t0:.0f} s)")
    return summary_df


SUMMARY_METRICS = [
    "val_f1",
    "test_f1",
    "test_precision",
    "test_recall",
    "test_recall_onset",
    "test_mae",
    "test_f1_peak",
    "test_f1_rain",
]


def _short(info: dict) -> str:
    return ", ".join(
        f"{k}={v}" for k, v in info.items() if np.isscalar(v) and k != "fit_seconds"
    )[:200]
