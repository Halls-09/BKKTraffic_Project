"""Daily monitoring: metrics per role, PSI drift against the champion's training data, triggers, gate.

Roles in the predictions table: champion, challenger (shadow), sgd (online learner, shadow),
profile (historical profile = the timetable baseline).
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from bkk_traffic.online import settings as S

ROLES = {
    "champion": "p_champion",
    "challenger": "p_challenger",
    "sgd": "p_sgd",
    "profile": "p_profile",
}
D, G = S.O["drift"], S.O["gate"]


# ------------------------------------------------------------------------------------------- PSI
def psi_spec(x: np.ndarray, bins: int) -> dict:
    x = np.asarray(x, np.float64)
    vals = np.unique(x[~np.isnan(x)])
    if len(vals) <= 12:
        return {"kind": "cat", "values": vals.tolist()}
    return {
        "kind": "num",
        "edges": np.unique(
            np.nanquantile(x, np.linspace(0, 1, bins + 1)[1:-1])
        ).tolist(),
    }


def psi_hist(x: np.ndarray, spec: dict) -> np.ndarray:
    """Share of rows per bin; the last bin is NaN, for categoricals the one before it is "unseen"."""
    x = np.asarray(x, np.float64)
    nan = np.isnan(x)
    if spec["kind"] == "cat":
        v = np.asarray(spec["values"], np.float64)
        i = np.searchsorted(v, x)
        hit = (
            (i < len(v)) & (v[np.minimum(i, max(len(v) - 1, 0))] == x)
            if len(v)
            else np.zeros(len(x), bool)
        )
        i = np.where(hit, i, len(v))
        nb = len(v) + 2
    else:
        i = np.searchsorted(np.asarray(spec["edges"], np.float64), x, side="right")
        nb = len(spec["edges"]) + 2
    i = np.where(nan, nb - 1, i)
    return np.bincount(i, minlength=nb).astype(np.float64) / max(len(x), 1)


def psi(ref: np.ndarray, cur: np.ndarray, eps: float = 1e-4) -> float:
    r, c = (
        np.clip(np.asarray(ref, np.float64), eps, None),
        np.clip(np.asarray(cur, np.float64), eps, None),
    )
    return float(np.sum((c - r) * np.log(c / r)))


def numeric_columns(X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Model input as float arrays (categoricals as their codes, missing = NaN)."""
    out = {}
    for c in X.columns:
        s = X[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            a = s.cat.codes.to_numpy().astype(np.float64)
            a[a < 0] = np.nan
        else:
            a = pd.to_numeric(s, errors="coerce").to_numpy(np.float64)
        out[c] = a
    return out


def reference(X: pd.DataFrame, scores: np.ndarray) -> tuple[dict, dict]:
    bins = int(D["psi_bins"])
    ref = {}
    for c, a in numeric_columns(X).items():
        sp = psi_spec(a, bins)
        ref[c] = {"spec": sp, "hist": psi_hist(a, sp).round(6).tolist()}
    sp = psi_spec(np.linspace(0, 1, 1001), bins)  # fixed probability bins
    return ref, {"spec": sp, "hist": psi_hist(scores, sp).round(6).tolist()}


# ---------------------------------------------------------------------------------------- metrics
def _ap(y: np.ndarray, s: np.ndarray) -> float:
    return (
        float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
    )


def labelled_predictions(
    con: duckdb.DuckDBPyConnection, t0: datetime, t1: datetime
) -> pd.DataFrame:
    """Predictions issued in (t0, t1] joined with their outcomes (target hour inside eval hours)."""
    h0, h1 = S.EVAL_HOURS
    return con.execute(
        f"""SELECT p.*, f.target_congested::INT AS y, coalesce(f.is_congested, FALSE) AS cur
            FROM predictions p
            JOIN {S.TABLE} f ON f.seg_id = p.seg_id AND f.ts = p.ts
            WHERE p.issue_time > ? AND p.issue_time <= ?
              AND f.ts >= ? AND f.ts < ?
              AND f.target_congested IS NOT NULL AND f.target_hour >= {h0} AND f.target_hour < {h1}""",
        [t0, t1, t0 - S.TICK, t1],
    ).df()


def role_metrics(d: pd.DataFrame, col: str) -> dict:
    m = d[col].notna().to_numpy()
    y, s, cur = (
        d["y"].to_numpy()[m],
        d[col].to_numpy(np.float64)[m],
        d["cur"].to_numpy()[m].astype(bool),
    )
    if not len(y):
        return {}
    rank = (
        pd.Series(s)
        .groupby(d["issue_time"].to_numpy()[m])
        .rank(method="first", ascending=False)
        .to_numpy()
    )
    top = rank <= S.TOP_K
    return {"n": len(y), "jam_rate": float(y.mean()), "pr_auc": _ap(y, s), "onset_pr_auc": _ap(y[~cur], s[~cur]),
            "brier": float(np.mean((s - y) ** 2)),
            "p_at_k": float(pd.Series(y[top]).groupby(d["issue_time"].to_numpy()[m][top]).mean().mean())}  # fmt: skip


def daily_metrics(con: duckdb.DuckDBPyConnection, day: date) -> list[dict]:
    t0 = datetime(day.year, day.month, day.day)
    d = labelled_predictions(con, t0, t0 + timedelta(days=1))
    rows = []
    for role, col in ROLES.items():
        r = role_metrics(d, col)
        if not r:
            continue
        ver = (
            d.loc[d[col].notna(), f"v_{role}"].mode()
            if f"v_{role}" in d
            else pd.Series(["-"])
        )
        r = {"day": day, "role": role, "version": str(ver.iloc[0]) if len(ver) else "-", **r,
             "f1": np.nan, "onset_recall": np.nan}  # fmt: skip
        if role == "champion":
            y, a, cur = (
                d["y"].to_numpy(),
                d["alert"].to_numpy().astype(bool),
                d["cur"].to_numpy().astype(bool),
            )
            tp, fp, fn = (
                int((a & (y == 1)).sum()),
                int((a & (y == 0)).sum()),
                int((~a & (y == 1)).sum()),
            )
            p = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            r["f1"] = 2 * p * rc / (p + rc) if p + rc else 0.0
            onset = ~cur & (y == 1)
            r["onset_recall"] = float(a[onset].mean()) if onset.any() else np.nan
        rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------ drift
def daily_drift(
    X: pd.DataFrame, champion_meta: dict, scores: np.ndarray
) -> pd.DataFrame:
    """PSI of the day's model inputs (and champion scores) against the champion's training data."""
    imp = champion_meta.get("importance", {})
    exclude = set(D["exclude"])
    ranked = [f for f in sorted(imp, key=imp.get, reverse=True) if f not in exclude]
    top = set(ranked[: int(D["top_features"])])
    out = []
    for c, a in numeric_columns(X).items():
        r = champion_meta["ref"].get(c)
        if r is None:
            continue
        out.append({"feature": c, "psi": psi(r["hist"], psi_hist(a, r["spec"])), "importance": imp.get(c, np.nan),
                    "top": c in top})  # fmt: skip
    sr = champion_meta["score_ref"]
    out.append({"feature": "__score__", "psi": psi(sr["hist"], psi_hist(scores, sr["spec"])), "importance": np.nan,
                "top": False})  # fmt: skip
    return pd.DataFrame(out)


def triggers(
    champ_day: dict | None, drift: pd.DataFrame | None, champion_meta: dict
) -> list[str]:
    """Reasons to train a challenger now (empty = none)."""
    out = []
    if drift is not None and len(drift):
        top = drift[drift["top"]]
        major = top[top["psi"] >= D["psi_major"]].sort_values("psi", ascending=False)
        if len(major) >= D["min_major_features"]:
            out.append(
                "feature drift: "
                + ", ".join(
                    f"{r.feature} {r.psi:.2f}" for r in major.head(3).itertuples()
                )
            )
    if champ_day:
        shift = champ_day["jam_rate"] - champion_meta.get(
            "jam_rate", champ_day["jam_rate"]
        )
        if abs(shift) > D["label_shift"]:
            out.append(
                f"label drift: อัตราติด {champ_day['jam_rate']:.3f} vs ตอนเทรน {champion_meta['jam_rate']:.3f}"
            )
        hold = champion_meta.get("holdout", {}).get("pr_auc")
        if (
            hold is not None
            and np.isfinite(champ_day["pr_auc"])
            and hold - champ_day["pr_auc"] > D["pr_auc_drop"]
        ):
            out.append(
                f"performance: PR-AUC {champ_day['pr_auc']:.3f} ต่ำกว่า holdout {hold:.3f}"
            )
    return out


# ------------------------------------------------------------------------------------------- gate
def gate(con: duckdb.DuckDBPyConnection, since: datetime, until: datetime) -> dict:
    """Champion vs challenger on every prediction both made in (since, until]."""
    d = labelled_predictions(con, since, until)
    d = d[d["p_challenger"].notna() & d["p_champion"].notna()]
    if d.empty:
        return {"ok": False, "reason": "no shadow predictions"}
    ch, cc = role_metrics(d, "p_champion"), role_metrics(d, "p_challenger")
    day = pd.to_datetime(d["issue_time"]).dt.date.to_numpy()
    daily = (
        d.assign(day=day)
        .groupby("day")
        .apply(
            lambda g: (
                _ap(g["y"].to_numpy(), g["p_challenger"].to_numpy())
                - _ap(g["y"].to_numpy(), g["p_champion"].to_numpy())
            ),
            include_groups=False,
        )
        .dropna()
    )
    n_days = len(daily)
    need = math.ceil(int(G["min_days_won"]) / int(S.O["shadow_days"]) * max(n_days, 1))
    checks = {
        "delta": cc["pr_auc"] - ch["pr_auc"] >= G["min_delta_pr_auc"],
        "days": int((daily > 0).sum()) >= need,
        "onset": ch["onset_pr_auc"] - cc["onset_pr_auc"] <= G["max_onset_drop"],
        "brier": cc["brier"] - ch["brier"] <= G["max_brier_increase"],
    }
    return {"ok": all(checks.values()), "checks": checks, "delta_pr_auc": cc["pr_auc"] - ch["pr_auc"],
            "days_won": int((daily > 0).sum()), "n_days": n_days, "champion": ch, "challenger": cc}  # fmt: skip
