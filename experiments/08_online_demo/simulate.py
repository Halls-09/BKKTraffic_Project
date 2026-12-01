"""Full prequential replay of the test period (no UI) -> numbers for the report.

    uv run python experiments/08_online_demo/simulate.py              # ~2-5 min
    uv run python experiments/08_online_demo/simulate.py --eta 0.005  # other online learning rate

writes experiments/08_online_demo/outputs/<YYYYMMDD-HHMMSS>/
    summary.md, metrics.csv (06-22 and all hours), daily_pr_auc.csv, bootstrap.csv,
    history.csv (per-tick PR-AUC / P@K), predictions.parquet, figures/*.png, meta.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import online as ol

plt.switch_backend("Agg")
INK2, GRID, SURFACE, BASE_GRAY = "#52514e", "#e6e5e1", "#fcfcfb", "#b8b7b0"
# (online model, its frozen twin): the difference is the effect of learning from the stream
PAIRS = [("sgd_online", "sgd_static"), ("profile_online", "profile_static"),
         ("sgd_online", "v1_static"), ("sgd_online", "profile_static")]  # fmt: skip


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ap(y, s) -> float:
    return (
        float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
    )


def overall(f: pd.DataFrame, mask: np.ndarray, tag: str) -> pd.DataFrame:
    d = f[mask]
    y = d["y"].to_numpy()
    rows = []
    for m, label in ol.MODELS.items():
        s = d[m].to_numpy(float)
        rank = d.groupby("ts")[m].rank(method="first", ascending=False).to_numpy()
        top = rank <= ol.P["evaluate"]["top_k"]
        rows.append({"hours": tag, "model": m, "label": label, "n": len(d), "base_rate": y.mean(),
                     "pr_auc": ap(y, s), "roc_auc": roc_auc_score(y, s), "brier": float(np.mean((s - y) ** 2)),
                     "onset_pr_auc": ap(y[d["cur"].to_numpy() == 0], s[d["cur"].to_numpy() == 0]),
                     f"p_at_{ol.P['evaluate']['top_k']}": d.loc[top].groupby("ts")["y"].mean().mean()})  # fmt: skip
    t = pd.DataFrame(rows)
    t["lift"] = t["pr_auc"] / t["base_rate"]
    return t


def main() -> None:
    ap_ = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap_.add_argument(
        "--eta", type=float, default=float(ol.P["online_sgd"]["online_eta0"])
    )
    args = ap_.parse_args()
    t0 = time.time()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = ol.HERE / "outputs" / run_id
    (out / "figures").mkdir(parents=True, exist_ok=True)

    stream = ol.load_stream()
    prior = ol.Profile.load()
    sgd, prep = ol.fit_warm(ol.load_warm())
    log(
        f"stream {len(stream.y):,} rows / {stream.n_ticks:,} ticks · warm SGD ready ({time.time() - t0:.0f}s)"
    )

    rp = ol.Replay(stream, prior, sgd, prep, eta_online=args.eta)
    per_day = 96
    while not rp.done:
        rp.run(per_day)
        log(f"  {str(stream.tick_ts[rp.k - 1])[:16]}  ticks {rp.k:,}/{stream.n_ticks:,}  "
            f"labels learned {rp.n_labels:,}")  # fmt: skip

    f = pd.DataFrame({"seg_code": stream.seg, "ts": stream.ts, "y": stream.y, "cur": stream.cur,
                      **{m: v for m, v in rp.scores.items()}})  # fmt: skip
    f["date"] = (f["ts"] + pd.Timedelta(minutes=60)).dt.date
    ev = stream.in_eval
    met = pd.concat(
        [overall(f, ev, "06-22"), overall(f, np.ones(len(f), bool), "all")],
        ignore_index=True,
    )

    rows = []
    for day, g in f[ev].groupby("date"):
        y = g["y"].to_numpy()
        rows += [
            {"date": str(day), "model": m, "pr_auc": ap(y, g[m].to_numpy(float))}
            for m in ol.MODELS
        ]
    daily = pd.DataFrame(rows)
    w = daily.pivot(index="date", columns="model", values="pr_auc")
    rng = np.random.default_rng(ol.SEED)
    nb = int(ol.P["evaluate"]["n_bootstrap"])
    idx = rng.integers(0, len(w), (nb, len(w)))
    boot = []
    for a, b in PAIRS:
        dlt = (w[a] - w[b]).to_numpy()
        means = np.nanmean(dlt[idx], axis=1)
        boot.append({"comparison": f"{a} - {b}", "mean_delta": float(np.nanmean(dlt)),
                     "ci_low": float(np.quantile(means, 0.025)), "ci_high": float(np.quantile(means, 0.975)),
                     "days_won": int((dlt > 0).sum()), "n_days": int(np.isfinite(dlt).sum())})  # fmt: skip
    boot = pd.DataFrame(boot)
    boot["significant"] = np.where(
        boot["ci_low"] > 0, "better", np.where(boot["ci_high"] < 0, "worse", "n.s.")
    )
    hist = rp.history_frame()

    # ---- figures
    plt.rcParams.update({"font.family": ["Tahoma", "Leelawadee UI", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for m, label in ol.MODELS.items():
        ax.plot(
            pd.to_datetime(w.index),
            w[m],
            "-o",
            ms=4,
            lw=2,
            color=ol.COLOR[m],
            label=label,
        )
    ax.set(ylabel="PR-AUC (06:00-22:00)", title="Daily PR-AUC: online vs frozen")
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID)
    fig.autofmt_xdate()
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(out / "figures" / "01_daily_pr_auc.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    gap = w["sgd_online"] - w["sgd_static"]
    gp = w["profile_online"] - w["profile_static"]
    ax.axhline(0, color=INK2, lw=1)
    ax.plot(pd.to_datetime(w.index), gap, "-o", ms=4, lw=2, color=ol.COLOR["sgd_online"],
            label="SGD: online - frozen")  # fmt: skip
    ax.plot(pd.to_datetime(w.index), gp, "-o", ms=4, lw=2, color=ol.COLOR["profile_online"],
            label="Profile: online - frozen")  # fmt: skip
    ax.set(
        ylabel="Δ PR-AUC per day",
        title="Does learning from the stream help, and does it grow over time?",
    )
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID)
    fig.autofmt_xdate()
    ax.legend(frameon=False, fontsize=8)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(out / "figures" / "02_online_gain_by_day.png", dpi=150)
    plt.close(fig)

    # ---- save
    csv = {"encoding": "utf-8-sig", "index": False}
    met.to_csv(out / "metrics.csv", **csv)
    daily.to_csv(out / "daily_pr_auc.csv", **csv)
    boot.to_csv(out / "bootstrap.csv", **csv)
    hist.to_csv(out / "history.csv", **csv)
    seg_ids = stream.segments["seg_id"].to_numpy()
    pred = (
        f.drop(columns="date")
        .assign(seg_id=seg_ids[f["seg_code"].to_numpy()])
        .drop(columns="seg_code")
    )
    pred.to_parquet(out / "predictions.parquet", index=False)

    def table(t: pd.DataFrame) -> str:
        lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
        lines += ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |"
                  for r in t.itertuples(index=False)]  # fmt: skip
        return "\n".join(lines)

    k = ol.P["evaluate"]["top_k"]
    summary = "\n".join([
        "# 08 · Online ML demo: ผล replay ช่วง test", "",
        (f"run `{run_id}` · {len(f):,} แถว · {stream.n_ticks:,} รอบ 15 นาที · label มาช้า "
         f"{ol.P['stream']['label_delay_minutes']} นาที · online eta0 = {args.eta}"), "",
        "## ภาพรวม (target 06:00-22:00)", "",
        table(met[met["hours"] == "06-22"][["label", "pr_auc", "lift", "roc_auc", "onset_pr_auc", f"p_at_{k}",
                                           "brier"]]),
        "", "## online ช่วยไหม (bootstrap ทีละวัน, PR-AUC)", "",
        table(boot), "",
    ])  # fmt: skip
    (out / "summary.md").write_text(summary + "\n", encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "run_id": run_id, "eta_online": args.eta, "params": ol.P, "n_rows": len(f), "n_ticks": stream.n_ticks,
        "labels_learned": rp.n_labels, "runtime_seconds": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")  # fmt: skip
    log(f"done ({(time.time() - t0) / 60:.1f} min) -> {out / 'summary.md'}")


if __name__ == "__main__":
    main()
