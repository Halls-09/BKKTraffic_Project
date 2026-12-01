"""Prequential online-learning engine shared by app.py (live demo) and simulate.py (full replay).

The test period is replayed one 15-minute tick at a time. At tick k (rows with ts = ts_k, forecast
issued at ts_k + 15 min) the engine:

  1. releases labels that exist by now: rows with ts <= ts_k - 60 min, whose target bucket
     [ts + 60, ts + 75) has ended by the issue time ts_k + 15. The online models learn from them
     (SGD partial_fit on the features they were scored with, + profile counts).
  2. scores the rows of tick k with every model, using only what was learned so far.

So every stored score is a genuine out-of-sample forecast (test-then-train).

Models
  v1_static       v1 LightGBM, trained to 23 Aug, never updated (scores read from file)
  profile_static  P(jam) of (segment, target slot, day type) from train only        == B2
  profile_online  same counts, + every label as it arrives                          online B2
  sgd_static      logistic SGD warm-started on train, never updated
  sgd_online      the same model, partial_fit on every arriving batch + online profile
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score

from bkk_traffic.config import load_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
P = yaml.safe_load((HERE / "params.yaml").read_text(encoding="utf-8"))
CFG = load_config()
SEED = int(CFG["project"]["seed"])
H0, H1 = CFG["transform"]["itic"]["eval_hours"]

DAYTYPES = {"workday": 0, "weekend": 1, "holiday": 2}
N_SLOTS = 96
BASE_FEATURES = list(P["online_sgd"]["base_features"])
PROFILE_FEATURES = [
    "prof_pct_t60",
    "prof_ratio_t60",
    "prof_pct_t",
    "prof_ratio_t",
    "ratio_vs_prof_t",
]
FEATURES = BASE_FEATURES + PROFILE_FEATURES
I_RATIO = BASE_FEATURES.index("ratio")

MODELS = {
    "sgd_online": "Logistic SGD (online)",
    "sgd_static": "Logistic SGD (frozen)",
    "profile_online": "Profile (online)",
    "profile_static": "B2 profile (frozen)",
    "v1_static": "v1 LightGBM (frozen)",
}
# dataviz reference palette, categorical slots in fixed order (light mode)
COLOR = {"sgd_online": "#2a78d6", "sgd_static": "#eb6834", "profile_online": "#1baf7a",
         "profile_static": "#eda100", "v1_static": "#e87ba4"}  # fmt: skip
SEQ_BLUE = [
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#2a78d6",
    "#1c5cab",
    "#104281",
    "#0d366b",
]


def slot(hour, minute) -> np.ndarray:
    return (np.asarray(hour, np.int16) * 4 + np.asarray(minute, np.int16) // 15).astype(
        np.int16
    )


# --------------------------------------------------------------------------------------- data
@dataclass
class Stream:
    """Labeled test rows sorted by ts, plus tick offsets and segment attributes."""

    seg: np.ndarray  # int32 segment code
    ts: np.ndarray  # datetime64[ns]
    slot_t60: np.ndarray  # int16 slot of the target time
    slot_t: np.ndarray  # int16 slot of ts
    dt: np.ndarray  # int8 day type of the target time
    y: np.ndarray  # int8 congested at t+60
    cur: np.ndarray  # int8 congested now
    target_ratio: np.ndarray
    X_base: np.ndarray  # float32 (n, len(BASE_FEATURES))
    p_v1: np.ndarray  # float32 static LightGBM score
    in_eval: np.ndarray  # bool target hour in eval_hours
    tick_ts: np.ndarray  # unique ts (sorted)
    offsets: np.ndarray  # rows of tick k = offsets[k]:offsets[k+1]
    segments: (
        pd.DataFrame
    )  # index = code: seg_id, lat, lon, district, road_name_th, ...

    @property
    def n_ticks(self) -> int:
        return len(self.tick_ts)

    def rows(self, k: int) -> slice:
        return slice(int(self.offsets[k]), int(self.offsets[k + 1]))


def load_stream(data: Path = DATA) -> Stream:
    df = pd.read_parquet(data / "stream.parquet")
    ts = df["ts"].to_numpy("datetime64[ns]")
    if not (np.diff(ts.astype(np.int64)) >= 0).all():
        raise ValueError("stream.parquet must be sorted by ts (run prepare.py)")
    tick_ts = np.unique(ts)
    offsets = np.searchsorted(ts, tick_ts, side="left")
    th = df["target_hour"].to_numpy()
    return Stream(
        seg=df["seg_code"].to_numpy(np.int32), ts=ts,
        slot_t60=slot(th, df["target_minute"]), slot_t=slot(df["hour"], df["minute"]),
        dt=df["dt"].to_numpy(np.int8), y=df["y"].to_numpy(np.int8), cur=df["cur"].to_numpy(np.int8),
        target_ratio=df["target_ratio"].to_numpy(np.float32),
        X_base=df[BASE_FEATURES].to_numpy(np.float32), p_v1=df["p_v1"].to_numpy(np.float32),
        in_eval=(th >= H0) & (th < H1), tick_ts=tick_ts,
        offsets=np.append(offsets, len(df)).astype(np.int64),
        segments=pd.read_parquet(data / "segments.parquet").set_index("seg_code"),
    )  # fmt: skip


def load_warm(data: Path = DATA) -> pd.DataFrame:
    return pd.read_parquet(data / "warm_train.parquet")


# ------------------------------------------------------------------------------------ profile
class Profile:
    """Counts per (segment, 15-min slot, day type): sum of y, sum of ratio, n."""

    def __init__(self, sy: np.ndarray, sr: np.ndarray, n: np.ndarray, min_obs: int):
        self.sy, self.sr, self.n, self.min_obs = sy, sr, n, min_obs

    @classmethod
    def load(cls, data: Path = DATA) -> Profile:
        z = np.load(data / "prior_profile.npz")
        return cls(z["sy"], z["sr"], z["n"], int(P["stream"]["min_profile_obs"]))

    def copy(self) -> Profile:
        return Profile(self.sy.copy(), self.sr.copy(), self.n.copy(), self.min_obs)

    @property
    def rate(self) -> float:
        return float(self.sy.sum() / max(self.n.sum(), 1))

    def add(self, seg, slot_, dt, y, ratio) -> None:
        idx = (seg, slot_, dt)
        np.add.at(self.sy, idx, y)
        np.add.at(self.sr, idx, np.nan_to_num(ratio))
        np.add.at(self.n, idx, 1)

    def lookup(self, seg, slot_, dt) -> tuple[np.ndarray, np.ndarray]:
        n = self.n[seg, slot_, dt]
        ok = n >= self.min_obs
        safe = np.maximum(n, 1)
        pct = np.where(ok, self.sy[seg, slot_, dt] / safe, np.nan)
        ratio = np.where(ok, self.sr[seg, slot_, dt] / safe, np.nan)
        return pct.astype(np.float32), ratio.astype(np.float32)


def profile_block(prof: Profile, seg, slot_t60, slot_t, dt, ratio) -> np.ndarray:
    """The 5 PROFILE_FEATURES, same definitions as the warm-start frame (prepare.py)."""
    p60, r60 = prof.lookup(seg, slot_t60, dt)
    p0, r0 = prof.lookup(seg, slot_t, dt)
    return np.column_stack([p60, r60, p0, r0, ratio - r0]).astype(np.float32)


# ------------------------------------------------------------------------------------- model
@dataclass
class Prep:
    """Median impute + standardise with constants fitted once on the warm-start frame."""

    med: np.ndarray
    mu: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> Prep:
        med = np.nanmedian(X, axis=0)
        Xi = np.where(np.isnan(X), med, X)
        sd = Xi.std(axis=0)
        return cls(med, Xi.mean(axis=0), np.where(sd > 0, sd, 1.0))

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isnan(X), self.med, X)
        return np.clip((X - self.mu) / self.sd, -10, 10).astype(np.float32)


def fit_warm(warm: pd.DataFrame) -> tuple[SGDClassifier, Prep]:
    """Logistic SGD on the train sample (out-of-fold profile features)."""
    c = P["online_sgd"]
    X = warm[FEATURES].to_numpy(np.float32)
    y = warm["y"].to_numpy(np.int8)
    prep = Prep.fit(X)
    Xs = prep.transform(X)
    sgd = SGDClassifier(loss="log_loss", alpha=float(c["alpha"]), learning_rate="constant",
                        eta0=float(c["warm_eta0"]), random_state=SEED)  # fmt: skip
    rng = np.random.default_rng(SEED)
    bs = int(c["warm_batch"])
    for _ in range(int(c["warm_epochs"])):
        order = rng.permutation(len(y))
        for i in range(0, len(y), bs):
            b = order[i : i + bs]
            sgd.partial_fit(Xs[b], y[b], classes=np.array([0, 1]))
    return sgd, prep


# ------------------------------------------------------------------------------------ replay
def _tick_metrics(y: np.ndarray, scores: dict[str, np.ndarray], k: int) -> dict:
    out = {}
    for m, s in scores.items():
        both = 0 < y.sum() < len(y)
        out[f"ap_{m}"] = float(average_precision_score(y, s)) if both else np.nan
        top = np.argsort(-s, kind="stable")[:k]
        out[f"p_at_k_{m}"] = float(y[top].mean()) if len(y) >= k else np.nan
    return out


class Replay:
    """State of one prequential run. step() = release due labels, then score the next tick."""

    def __init__(self, stream: Stream, prior: Profile, sgd: SGDClassifier, prep: Prep,
                 eta_online: float | None = None):  # fmt: skip
        self.s = stream
        self.prep = prep
        self.prof_static = prior
        self.prof_online = prior.copy()
        self.prior_rate = prior.rate
        self.sgd_static = sgd
        self.sgd_online = copy.deepcopy(sgd)
        self.eta_online = float(eta_online or P["online_sgd"]["online_eta0"])
        self.sgd_online.set_params(eta0=self.eta_online)
        self.coef_start = sgd.coef_.ravel().copy()
        self.delay = np.timedelta64(int(P["stream"]["label_delay_minutes"]), "m")
        self.k_top = int(P["evaluate"]["top_k"])
        n = len(stream.y)
        self.scores = {m: np.full(n, np.nan, np.float32) for m in MODELS}
        self.k = 0  # next tick to score
        self.n_released = 0  # ticks [0, n_released) have known labels
        self.n_labels = 0  # labels learned by the online models
        self.last_batch = 0
        self.pending: dict[
            int, np.ndarray
        ] = {}  # tick -> scaled online features it was scored with
        self.history: list[dict] = []  # one row per released tick (eval hours only)

    @property
    def done(self) -> bool:
        return self.k >= self.s.n_ticks

    def run(self, n_ticks: int) -> int:
        done = 0
        while done < n_ticks and self.step():
            done += 1
        return done

    def step(self) -> bool:
        if self.done:
            return False
        cutoff = self.s.tick_ts[self.k] - self.delay
        self.last_batch = 0
        while self.n_released < self.k and self.s.tick_ts[self.n_released] <= cutoff:
            self._release(self.n_released)
            self.n_released += 1
        self._issue(self.k)
        self.k += 1
        return True

    def _issue(self, k: int) -> None:
        s, r = self.s, self.s.rows(k)
        base = s.X_base[r]
        args = (s.seg[r], s.slot_t60[r], s.slot_t[r], s.dt[r], base[:, I_RATIO])
        x_st = self.prep.transform(
            np.hstack([base, profile_block(self.prof_static, *args)])
        )
        x_on = self.prep.transform(
            np.hstack([base, profile_block(self.prof_online, *args)])
        )
        self.scores["sgd_static"][r] = self.sgd_static.predict_proba(x_st)[:, 1]
        self.scores["sgd_online"][r] = self.sgd_online.predict_proba(x_on)[:, 1]
        for name, prof in (
            ("profile_static", self.prof_static),
            ("profile_online", self.prof_online),
        ):
            p60, _ = prof.lookup(s.seg[r], s.slot_t60[r], s.dt[r])
            self.scores[name][r] = np.where(np.isnan(p60), self.prior_rate, p60)
        self.scores["v1_static"][r] = s.p_v1[r]
        self.pending[k] = x_on

    def _release(self, j: int) -> None:
        s, r = self.s, self.s.rows(j)
        y = s.y[r]
        # learn from the features the model actually used for this forecast, then update counts
        self.sgd_online.partial_fit(self.pending.pop(j), y)
        self.prof_online.add(s.seg[r], s.slot_t60[r], s.dt[r], y, s.target_ratio[r])
        self.n_labels += len(y)
        self.last_batch += len(y)
        ev = s.in_eval[r]
        if ev.sum() >= self.k_top:
            row = {
                "tick": j,
                "ts": s.tick_ts[j],
                "n": int(ev.sum()),
                "jam_rate": float(y[ev].mean()),
            }
            row.update(
                _tick_metrics(
                    y[ev], {m: v[r][ev] for m, v in self.scores.items()}, self.k_top
                )
            )
            self.history.append(row)

    # ------------------------------------------------------------------ views for the app
    def history_frame(self, window: int | None = None) -> pd.DataFrame:
        h = pd.DataFrame(self.history)
        if h.empty:
            return h
        w = int(window or P["evaluate"]["rolling_ticks"])
        cols = [c for c in h.columns if c.startswith(("ap_", "p_at_k_"))]
        h[cols] = h[cols].rolling(w, min_periods=max(4, w // 4)).mean()
        return h

    def tick_frame(self, k: int) -> pd.DataFrame:
        """Rows of tick k with every score, segment attributes and (if released) the outcome."""
        s, r = self.s, self.s.rows(k)
        df = s.segments.loc[s.seg[r]].reset_index()
        for m in MODELS:
            df[m] = self.scores[m][r]
        df["now_jammed"] = s.cur[r].astype(bool)
        df["known"] = k < self.n_released
        df["jammed_in_1h"] = np.where(df["known"], s.y[r].astype(float), np.nan)
        return df

    def coef_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"feature": FEATURES, "warm start": self.coef_start,
                             "online now": self.sgd_online.coef_.ravel()})  # fmt: skip
