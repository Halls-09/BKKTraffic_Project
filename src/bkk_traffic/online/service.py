"""The three jobs of the online system. Airflow DAGs and replay call these and nothing else.

bootstrap()            first champion (outcomes known before START), SGD warm start, first profile
run_tick(now)          every 15 min: learn from outcomes that just arrived, then score the bucket that just ended
run_nightly(now)       once a day after nightly_at: metrics + drift of yesterday, gate, profile refresh, retrain
"""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl

from bkk_traffic.online import data, models, monitor, store
from bkk_traffic.online import settings as S


def bootstrap(force: bool = False) -> str:
    """Create the system as it would be on the morning of START. Idempotent unless force."""
    with store.connect() as con:
        champ = models.load("champion")
        if champ is not None and not force:
            return f"already bootstrapped (champion v{champ.version})"
        n = data.refresh_profile(con, S.START)
        booster, meta = models.train_lightgbm(S.START)
        version = models.register(booster, meta, "champion")
        models.set_alias("challenger", None)
        sgd = models.warm_sgd(S.START)
        sgd.last_learned = (
            S.START - S.LEARN_LAG
        )  # outcomes known at START are in the warm start
        sgd.save()
        store.log_event(con, S.START, "BOOTSTRAP",
                        f"champion v{version} (outcomes ถึง {S.START:%d %b}, holdout PR-AUC "
                        f"{meta['holdout']['pr_auc']:.3f}, threshold {meta['threshold']:.3f}) · profile {n:,} outcomes · "
                        f"SGD warm start")  # fmt: skip
        return f"champion v{version}"


def _learn(con, sgd: models.OnlineSGD, now: datetime, rows_fn) -> int:
    """partial_fit on every row whose outcome is known by `now` and not learned yet."""
    upto = now - S.LEARN_LAG  # newest ts with a known outcome
    start = (sgd.last_learned + S.TICK) if sgd.last_learned else upto
    if start > upto:
        return 0
    n = sgd.learn(rows_fn(con, start, upto + S.TICK), now)
    sgd.last_learned = upto
    return n


def run_tick(now: datetime, rows_fn=None, save_sgd: bool = True) -> dict:
    """One tick at issue time `now` (a multiple of 15 minutes)."""
    t0 = time.time()
    rows_fn = rows_fn or data.rows
    ts = now - S.TICK
    with store.connect() as con:
        champ, chal = models.load("champion"), models.load("challenger")
        if champ is None:
            raise RuntimeError("ยังไม่มี champion — รัน bootstrap ก่อน")
        sgd = models.OnlineSGD.load()
        n_learned = (
            _learn(con, sgd, now, rows_fn) if sgd else 0
        )  # 1) outcomes that arrived
        r = rows_fn(con, ts, ts + S.TICK)  # 2) the bucket that just ended
        n = r.height
        con.execute("DELETE FROM predictions WHERE issue_time = ?", [now])
        if n:
            pc = champ.predict(r)
            rate = float(champ.meta["jam_rate"])
            prof = (
                r["hist_pct_congested_t60"]
                .fill_null(rate)
                .to_numpy()
                .astype(np.float32)
            )
            out = pd.DataFrame({
                "issue_time": now, "ts": r["ts"].to_numpy(), "seg_id": r["seg_id"].to_numpy(),
                "p_champion": pc, "v_champion": champ.version, "alert": pc >= champ.threshold,
                "rank_champion": pd.Series(-pc).rank(method="first").astype("int32").to_numpy(),
                "p_challenger": chal.predict(r) if chal else np.full(n, np.nan, np.float32),
                "v_challenger": chal.version if chal else None,
                "p_sgd": sgd.predict(r) if sgd else np.full(n, np.nan, np.float32),
                "p_profile": prof,
            })  # fmt: skip
            con.register("out_df", out)
            con.execute("INSERT INTO predictions SELECT * FROM out_df")
            con.unregister("out_df")
        if sgd and save_sgd:
            sgd.save()
        sec = time.time() - t0
        con.execute("INSERT OR REPLACE INTO ticks VALUES (?, ?, ?, ?, ?, ?)",
                    [now, n, n_learned, champ.version, chal.version if chal else None, sec])  # fmt: skip
    return {
        "now": now,
        "scored": n,
        "learned": n_learned,
        "seconds": round(sec, 2),
        "sgd": sgd,
    }


def run_nightly(now: datetime, require_complete: bool = True) -> dict:
    """Evaluate the day before `now`, check drift, decide a pending challenger, refresh, maybe retrain."""
    day: date = (now - timedelta(days=1)).date()
    d0 = datetime(day.year, day.month, day.day)
    with store.connect() as con:
        if require_complete:
            n_ticks = con.execute("SELECT count(*) FROM ticks WHERE issue_time > ? AND issue_time <= ?",
                                  [d0, d0 + timedelta(days=1)]).fetchone()[0]  # fmt: skip
            if n_ticks < 96:
                return {"status": "incomplete", "day": day, "ticks": int(n_ticks)}
        champ, chal = models.load("champion"), models.load("challenger")
        # 1) metrics of yesterday for every role
        m = monitor.daily_metrics(con, day)
        con.execute("DELETE FROM daily_metrics WHERE day = ?", [day])
        if m:
            con.register("m_df", pd.DataFrame(m))
            con.execute("INSERT INTO daily_metrics SELECT day, role, version, n, jam_rate, pr_auc, onset_pr_auc, brier, "
                        "p_at_k, f1, onset_recall FROM m_df")  # fmt: skip
            con.unregister("m_df")
        champ_day = next((r for r in m if r["role"] == "champion"), None)
        # 2) drift of yesterday's inputs (profile still as it was yesterday) and champion scores
        r = data.rows(con, d0, d0 + timedelta(days=1))
        scores = con.execute("SELECT p_champion FROM predictions WHERE issue_time > ? AND issue_time <= ?",
                             [d0, d0 + timedelta(days=1)]).df()["p_champion"].to_numpy()  # fmt: skip
        drift = (
            monitor.daily_drift(champ.X(r), champ.meta, scores)
            if r.height
            else pd.DataFrame()
        )
        con.execute("DELETE FROM daily_drift WHERE day = ?", [day])
        if len(drift):
            con.register("d_df", drift.assign(day=day, version=champ.version))
            con.execute(
                "INSERT INTO daily_drift SELECT day, version, feature, psi, importance, top FROM d_df"
            )
            con.unregister("d_df")
        reasons = monitor.triggers(champ_day, drift, champ.meta)
        if reasons:
            store.log_event(con, now, "DRIFT", " | ".join(reasons))
        # 3) decide the pending challenger after shadow_days full days of shadow predictions
        decided = None
        if chal is not None:
            since = con.execute("SELECT min(issue_time) FROM predictions WHERE v_challenger = ?",
                                [chal.version]).fetchone()[0]  # fmt: skip
            if since is not None and (d0 + timedelta(days=1) - since) >= timedelta(
                days=int(S.O["shadow_days"])
            ):
                g = monitor.gate(con, since - S.TICK, d0 + timedelta(days=1))
                if g["ok"]:
                    models.set_alias("champion", chal.version)
                    store.log_event(con, now, "PROMOTE",
                                    f"v{chal.version} แทน v{champ.version}: ΔPR-AUC {g['delta_pr_auc']:+.4f}, "
                                    f"ชนะ {g['days_won']}/{g['n_days']} วัน")  # fmt: skip
                    champ = chal
                else:
                    fails = [k for k, v in g.get("checks", {}).items() if not v] or [
                        g.get("reason", "")
                    ]
                    store.log_event(con, now, "REJECT",
                                    f"v{chal.version}: ΔPR-AUC {g.get('delta_pr_auc', float('nan')):+.4f} "
                                    f"ไม่ผ่าน {', '.join(fails)} → คง v{champ.version}")  # fmt: skip
                models.set_alias("challenger", None)
                chal, decided = None, g
        # 4) profile with everything known by now (used from the next tick on)
        n_prof = data.refresh_profile(con, now)
        # 5) retrain: weekly, or early when monitoring says so; one challenger at a time
        trained = None
        # count from the last training of ANY model (a rejected challenger also resets the clock)
        last_train = con.execute(
            "SELECT max(time) FROM events WHERE type IN ('TRAIN', 'BOOTSTRAP')"
        ).fetchone()[0]
        last_train = last_train or champ.cutoff
        due = (now - last_train) >= timedelta(days=int(S.O["retrain"]["every_days"]))
        if chal is None and (due or reasons):
            t = time.time()
            booster, meta = models.train_lightgbm(now)
            trained = models.register(booster, meta, "challenger")
            store.log_event(con, now, "TRAIN",
                            f"challenger v{trained} (outcomes ถึง {now:%d %b %H:%M}, {'ครบรอบ' if due else 'มีสัญญาณ'}; "
                            f"holdout PR-AUC {meta['holdout']['pr_auc']:.3f}, {time.time() - t:.0f}s) · shadow "
                            f"{S.O['shadow_days']} วัน")  # fmt: skip
    return {"status": "ok", "day": day, "reasons": reasons, "decided": decided, "trained": trained,
            "profile_outcomes": n_prof, "champion": champ.version}  # fmt: skip


def latest_alerts(con, k: int = S.TOP_K) -> pl.DataFrame:
    """Top-k roads of the newest tick (for the dashboard / an API)."""
    return pl.from_arrow(
        con.execute(
            """SELECT * FROM predictions WHERE issue_time = (SELECT max(issue_time) FROM predictions)
           ORDER BY p_champion DESC LIMIT ?""",
            [k],
        ).to_arrow_table()
    )
