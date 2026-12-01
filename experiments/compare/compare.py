"""Collect the latest full run of every model folder into one comparison table + the H1 check.

For each experiments/<model>/outputs/<session>/ it takes the newest session that
  * evaluated the full val/test splits (no --max-eval-days), and
  * has no --tag (tagged runs are ablations / side experiments; include them with --include-tagged)

H1 (proposal 5): a model must beat B1_hist on test in BOTH F1 and recall of "เริ่มติดใหม่".

    uv run python experiments/compare/compare.py
    uv run python experiments/compare/compare.py --include-tagged
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

EXPERIMENTS = Path(__file__).resolve().parents[1]
FOLDERS = ["baselines", "linear", "lightgbm", "hist_gbm", "random_forest", "mlp"]
COLS = [
    "model",
    "family",
    "val_f1",
    "test_f1",
    "test_precision",
    "test_recall",
    "test_recall_onset",
    "test_mae",
    "test_f1_peak",
    "test_f1_rain",
    "threshold",
    "fit_seconds",
    "train_rows",
    "session",
    "folder",
]


def to_markdown(df: pd.DataFrame) -> str:
    """Minimal Markdown table (avoids the optional `tabulate` dependency of DataFrame.to_markdown)."""
    cells = df.astype(object).where(df.notna(), "")
    lines = [
        "| " + " | ".join(map(str, df.columns)) + " |",
        "|" + "---|" * len(df.columns),
    ]
    lines += [
        "| " + " | ".join(map(str, r)) + " |" for r in cells.itertuples(index=False)
    ]
    return "\n".join(lines)


def latest_runs(include_tagged: bool) -> pd.DataFrame:
    rows = []
    for folder in FOLDERS:
        sessions = sorted(
            (EXPERIMENTS / folder / "outputs").glob("*/summary.csv"), reverse=True
        )
        seen = set()
        for s in sessions:
            meta = json.loads((s.parent / "meta.json").read_text(encoding="utf-8"))
            if meta.get("max_eval_days") or (meta.get("tag") and not include_tagged):
                continue
            df = pd.read_csv(s)
            df = df[~df["model"].isin(seen)]  # newest session wins per model
            if df.empty:
                continue
            seen |= set(df["model"])
            rows.append(
                df.assign(
                    session=meta["session"],
                    folder=folder,
                    train_rows=meta["train_rows"],
                    tag=meta.get("tag", ""),
                )
            )
    if not rows:
        raise SystemExit(
            "ยังไม่มีผลการรันแบบเต็มในโฟลเดอร์ใดเลย (รัน experiments/<model>/train.py ก่อน)"
        )
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--include-tagged", action="store_true")
    a = p.parse_args()

    df = latest_runs(a.include_tagged)
    cols = [c for c in COLS if c in df.columns] + (["tag"] if a.include_tagged else [])
    df = df[cols].sort_values("test_f1", ascending=False).reset_index(drop=True)

    b1 = df[df["model"] == "B1_hist"]
    if len(b1):
        f1_ref, onset_ref = (
            float(b1["test_f1"].iloc[0]),
            float(b1["test_recall_onset"].iloc[0]),
        )
        df["beats_B1_f1"] = (df["test_f1"] > f1_ref).astype("boolean")
        df["beats_B1_onset"] = (df["test_recall_onset"] > onset_ref).astype("boolean")
        df["H1_pass"] = df["beats_B1_f1"] & df["beats_B1_onset"]
        df.loc[
            df["family"] == "baseline", ["beats_B1_f1", "beats_B1_onset", "H1_pass"]
        ] = pd.NA
    else:
        print(
            "⚠️  ยังไม่มีผลของ B1_hist (รัน experiments/baselines/train.py) จึงยังตรวจ H1 ไม่ได้"
        )

    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "comparison.csv", index=False)
    show = df.drop(
        columns=[c for c in ("session", "folder", "fit_seconds") if c in df.columns]
    )
    (out / "comparison.md").write_text(
        "# Model comparison (test split, target 06:00-22:00)\n\n"
        + to_markdown(show.round(4))
        + "\n\nthreshold: ratio models = congested when predicted ratio < threshold; "
        "classifiers = when P(ติด) >= threshold. Chosen on validation (max F1).\n",
        encoding="utf-8",
    )
    pd.set_option("display.width", 250)
    print(show.round(4).to_string(index=False))
    print(f"\n-> {out / 'comparison.csv'}\n-> {out / 'comparison.md'}")


if __name__ == "__main__":
    main()
