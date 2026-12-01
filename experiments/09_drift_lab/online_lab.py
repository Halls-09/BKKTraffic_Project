"""Online drift lab engine: everything happens as the stream advances, one 15-minute tick per step().

step() at tick k (rows with ts = ts_k, forecast issued at ts_k + 15 min):
  1. RELEASE labels that exist by now (ts <= ts_k - 60 min). Online models learn from the features
     they were scored with; label-drift and Page-Hinkley monitors update; a running competition
     collects evidence and is decided once it has `competition.days` of outcomes.
  2. ISSUE: every model scores tick k with what it knows now; the feature / score PSI windows update.
  3. ALARMS: feature drift, prediction drift (no labels needed), label drift, performance drift (labels).
     MONITORING + any alarm -> open a competition (and spawn a fresh "refit" challenger).

States: MONITORING -> COMPETING (collect `days` of outcomes) -> PROMOTE / KEEP -> COOLDOWN -> MONITORING
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score

from bkk_traffic.config import load_config

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_online"
P = yaml.safe_load((HERE / "params.yaml").read_text(encoding="utf-8"))
CFG = load_config()
SEED = int(CFG["project"]["seed"])
H0, H1 = CFG["transform"]["itic"]["eval_hours"]
M, D, C = P["models"], P["drift"], P["competition"]
DAYTYPES = {"workday": 0, "weekend": 1, "holiday": 2}
N_SLOTS, TPD = 96, 96  # slots per day, ticks per day
DELAY = np.timedelta64(int(P["stream"]["label_delay_minutes"]), "m")

BASE = list(P["features"])
PROFILE = [
    "prof_pct_t60",
    "prof_ratio_t60",
    "prof_pct_t",
    "prof_ratio_t",
    "ratio_vs_prof_t",
]
FEATURES = BASE + PROFILE
I_RATIO = BASE.index("ratio")

LABEL = {"sgd_frozen": "SGD frozen (v001)", "sgd_slow": "SGD online · ช้า", "sgd_fast": "SGD online · เร็ว",
         "profile_online": "Profile online", "profile_recent": "Profile ลืมของเก่า", "b2_frozen": "B2 frozen"}  # fmt: skip
# dataviz reference palette, categorical slots in fixed order; the timetable baseline is neutral gray
COLOR = {"sgd_frozen": "#eb6834", "sgd_slow": "#1baf7a", "sgd_fast": "#2a78d6", "profile_online": "#eda100",
         "profile_recent": "#e87ba4", "b2_frozen": "#b8b7b0"}  # fmt: skip
REFIT_COLORS = ["#6250d6", "#008300"]


def slot(hour, minute) -> np.ndarray:
    return (np.asarray(hour, np.int16) * 4 + np.asarray(minute, np.int16) // 15).astype(
        np.int16
    )


# ------------------------------------------------------------------------------------- data
@dataclass
class Stream:
    seg: np.ndarray
    ts: np.ndarray
    slot60: np.ndarray
    slot0: np.ndarray
    dt: np.ndarray
    y: np.ndarray
    cur: np.ndarray
    target_ratio: np.ndarray
    X_base: np.ndarray
    in_eval: np.ndarray
    day: np.ndarray  # day index of the TARGET time (for daily wins)
    tick_ts: np.ndarray
    tick_day: np.ndarray  # day index of each tick
    offsets: np.ndarray
    day0: np.datetime64

    @property
    def n_ticks(self) -> int:
        return len(self.tick_ts)

    def rows(self, k: int) -> slice:
        return slice(int(self.offsets[k]), int(self.offsets[k + 1]))


def load_stream(data: Path = DATA) -> Stream:
    df = pd.read_parquet(data / "stream.parquet")
    ts = df["ts"].to_numpy("datetime64[ns]")
    tick_ts = np.unique(ts)
    day0 = tick_ts[0].astype("datetime64[D]")
    one = np.timedelta64(1, "D")
    th = df["target_hour"].to_numpy()
    return Stream(
        seg=df["seg_code"].to_numpy(np.int32), ts=ts,
        slot60=slot(th, df["target_minute"]), slot0=slot(df["hour"], df["minute"]),
        dt=df["dt"].to_numpy(np.int8), y=df["y"].to_numpy(np.int8), cur=df["cur"].to_numpy(np.int8),
        target_ratio=df["target_ratio"].to_numpy(np.float32), X_base=df[BASE].to_numpy(np.float32),
        in_eval=(th >= H0) & (th < H1),
        day=((ts + DELAY).astype("datetime64[D]") - day0) // one,
        tick_ts=tick_ts, tick_day=(tick_ts.astype("datetime64[D]") - day0) // one,
        offsets=np.append(np.searchsorted(ts, tick_ts, side="left"), len(df)).astype(np.int64), day0=day0,
    )  # fmt: skip


# ----------------------------------------------------------------------------------- profile
class Profile:
    def __init__(self, sy, sr, n, min_obs: int):
        self.sy, self.sr, self.n, self.min_obs = sy, sr, n, min_obs

    @classmethod
    def load(cls, data: Path = DATA) -> Profile:
        z = np.load(data / "prior_profile.npz")
        return cls(z["sy"].astype(np.float64), z["sr"].astype(np.float64), z["n"].astype(np.float64),
                   int(P["stream"]["min_profile_obs"]))  # fmt: skip

    def copy(self) -> Profile:
        return Profile(self.sy.copy(), self.sr.copy(), self.n.copy(), self.min_obs)

    @property
    def rate(self) -> float:
        return float(self.sy.sum() / max(self.n.sum(), 1))

    def add(self, seg, s, dt, y, ratio) -> None:
        idx = (seg, s, dt)
        np.add.at(self.sy, idx, y)
        np.add.at(self.sr, idx, np.nan_to_num(ratio))
        np.add.at(self.n, idx, 1.0)

    def decay(self, f: float) -> None:
        self.sy *= f
        self.sr *= f
        self.n *= f

    def lookup(self, seg, s, dt) -> tuple[np.ndarray, np.ndarray]:
        n = self.n[seg, s, dt]
        ok = n >= self.min_obs * 0.999  # decayed counts are fractional
        safe = np.maximum(n, 1e-9)
        return (np.where(ok, self.sy[seg, s, dt] / safe, np.nan).astype(np.float32),
                np.where(ok, self.sr[seg, s, dt] / safe, np.nan).astype(np.float32))  # fmt: skip


def profile_block(prof: Profile, seg, s60, s0, dt, ratio) -> np.ndarray:
    p60, r60 = prof.lookup(seg, s60, dt)
    p0, r0 = prof.lookup(seg, s0, dt)
    return np.column_stack([p60, r60, p0, r0, ratio - r0]).astype(np.float32)


# ------------------------------------------------------------------------------------- model
@dataclass
class Prep:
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
        return np.clip(
            (np.where(np.isnan(X), self.med, X) - self.mu) / self.sd, -10, 10
        ).astype(np.float32)


def sgd_fit(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int,
    eta: float,
    init: SGDClassifier | None = None,
) -> SGDClassifier:
    sgd = (
        copy.deepcopy(init)
        if init is not None
        else SGDClassifier(
            loss="log_loss",
            alpha=float(M["alpha"]),
            learning_rate="constant",
            eta0=eta,
            random_state=SEED,
        )
    )
    sgd.set_params(eta0=eta)
    rng = np.random.default_rng(SEED)
    bs = int(M["batch"])
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for i in range(0, len(y), bs):
            b = order[i : i + bs]
            sgd.partial_fit(X[b], y[b], classes=np.array([0, 1]))
    return sgd


@dataclass
class Warm:
    sgd: SGDClassifier
    prep: Prep
    X_raw: np.ndarray  # unscaled warm features (PSI reference)
    X: np.ndarray  # scaled
    y: np.ndarray
    prof_pct: (
        np.ndarray
    )  # out-of-fold profile P(jam) (score reference for profile models)


def fit_warm(data: Path = DATA) -> Warm:
    w = pd.read_parquet(data / "warm_train.parquet")
    X_raw = w[FEATURES].to_numpy(np.float32)
    y = w["y"].to_numpy(np.int8)
    prep = Prep.fit(X_raw)
    X = prep.transform(X_raw)
    sgd = sgd_fit(X, y, int(M["warm_epochs"]), float(M["warm_eta0"]))
    return Warm(
        sgd,
        prep,
        X_raw,
        X,
        y,
        w["prof_pct_t60"].fillna(float(y.mean())).to_numpy(np.float32),
    )


@dataclass
class Model:
    name: str
    kind: str  # "sgd" | "profile"
    view: str  # profile used for features / scores: "prior" | "online" | "recent"
    sgd: SGDClassifier | None = None
    learns: bool = False
    born_tick: int = 0


# --------------------------------------------------------------------------------------- PSI
def make_spec(x: np.ndarray, bins: int) -> dict:
    x = np.asarray(x, np.float64)
    vals = np.unique(x[~np.isnan(x)])
    if len(vals) <= 12:
        return {"kind": "cat", "values": vals, "nb": len(vals) + 2}  # + unseen + NaN
    edges = np.unique(np.nanquantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
    return {"kind": "num", "edges": edges, "nb": len(edges) + 2}  # + NaN


def bin_counts(x: np.ndarray, spec: dict) -> np.ndarray:
    x = np.asarray(x, np.float64)
    nan = np.isnan(x)
    if spec["kind"] == "cat":
        v = spec["values"]
        i = np.searchsorted(v, x)
        hit = (
            (i < len(v)) & (v[np.minimum(i, max(len(v) - 1, 0))] == x)
            if len(v)
            else np.zeros(len(x), bool)
        )
        i = np.where(hit, i, len(v))
    else:
        i = np.searchsorted(spec["edges"], x, side="right")
    i = np.where(nan, spec["nb"] - 1, i)
    return np.bincount(i, minlength=spec["nb"]).astype(np.float64)


def psi(ref_p: np.ndarray, cur_c: np.ndarray, eps: float = 1e-4) -> float:
    tot = cur_c.sum()
    if tot <= 0:
        return float("nan")
    r = np.clip(ref_p, eps, None)
    c = np.clip(cur_c / tot, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


class PageHinkley:
    """Detect a sustained increase in the mean of x (here: Champion log loss minus B2 log loss)."""

    def __init__(self, delta: float, lam: float, min_n: int):
        self.delta, self.lam, self.min_n = delta, lam, min_n
        self.reset()

    def reset(self) -> None:
        self.n, self.mean, self.cum, self.min_cum = 0, 0.0, 0.0, 0.0

    @property
    def stat(self) -> float:
        return self.cum - self.min_cum

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.cum += x - self.mean - self.delta
        self.min_cum = min(self.min_cum, self.cum)
        return self.n >= self.min_n and self.stat > self.lam


def _ap(y, s) -> float:
    return (
        float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
    )


def _logloss(y, p) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ---------------------------------------------------------------------------------------- lab
class Lab:
    def __init__(self, stream: Stream, prior: Profile, warm: Warm):
        self.s, self.warm, self.prep = stream, warm, warm.prep
        self.prof = {"prior": prior, "online": prior.copy(), "recent": prior.copy()}
        self.prior_rate = prior.rate
        self.decay = 0.5 ** (1.0 / float(M["recent_half_life_days"]))
        sgd = warm.sgd
        self.models: dict[str, Model] = {
            "sgd_frozen": Model("sgd_frozen", "sgd", "prior", sgd, learns=False),
            "sgd_slow": Model("sgd_slow", "sgd", "online", sgd_fit(warm.X[:0], warm.y[:0], 0, M["online_slow_eta0"], sgd), True),
            "sgd_fast": Model("sgd_fast", "sgd", "online", sgd_fit(warm.X[:0], warm.y[:0], 0, M["online_fast_eta0"], sgd), True),
            "profile_online": Model("profile_online", "profile", "online"),
            "profile_recent": Model("profile_recent", "profile", "recent"),
            "b2_frozen": Model("b2_frozen", "profile", "prior"),
        }  # fmt: skip
        self.labels, self.colors = dict(LABEL), dict(COLOR)
        n = len(stream.y)
        self.scores = {m: np.full(n, np.nan, np.float32) for m in self.models}
        self.champion = "sgd_frozen"
        self.champion_since = 0
        self.coef0 = pd.Series(np.abs(sgd.coef_.ravel()), index=FEATURES)
        self.top = [
            f
            for f in self.coef0.sort_values(ascending=False).index
            if f not in D["exclude"]
        ][: int(D["top_features"])]

        # ---- drift monitors
        bins = int(D["psi_bins"])
        self.specs = [make_spec(warm.X_raw[:, i], bins) for i in range(len(FEATURES))]
        self.ref = [
            bin_counts(warm.X_raw[:, i], sp) / len(warm.y)
            for i, sp in enumerate(self.specs)
        ]
        self.score_spec = make_spec(
            np.linspace(0, 1, 1001), bins
        )  # fixed probability bins
        self.score_ref = bin_counts(
            self._warm_scores(self.champion), self.score_spec
        ) / len(warm.y)
        self.label_ref = float(warm.y.mean())
        self.win_ticks = int(D["window_days"]) * TPD
        self.win: deque = deque()  # feature bin counts per tick
        self.win_feat = [np.zeros(sp["nb"]) for sp in self.specs]
        self.swin: deque = deque()  # Champion score counts per tick
        self.win_score = np.zeros(
            self.score_spec["nb"]
        )  # (reset when the Champion changes)
        self.lab_win: deque = deque()
        self.lab_sum = np.zeros(2)  # (jams, rows) of eval rows
        self.ph = PageHinkley(
            float(D["ph_delta"]), float(D["ph_lambda"]), int(D["ph_min_ticks"])
        )
        self.psi_now: dict[str, float] = {}
        self.score_psi = float("nan")
        self.active: dict[str, str] = {}  # alarm kind -> detail

        # ---- clock / state
        self.k, self.n_released, self.n_labels, self.last_batch = 0, 0, 0, 0
        self.pending: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.buffer: deque = deque(
            maxlen=int(M["refit_days"]) * TPD
        )  # (X_recent, y) per released tick
        self.cur_day = int(stream.tick_day[0])
        self.state, self.comp, self.cooldown_until = "MONITORING", None, -1
        self.n_comp, self.n_refit = 0, 0
        self.history: list[dict] = []
        self.drift_hist: list[dict] = []
        self.events: list[dict] = []
        self.decisions: list[dict] = []
        self._live_cache: tuple[int, pd.DataFrame] | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def done(self) -> bool:
        return self.k >= self.s.n_ticks

    def now(self) -> pd.Timestamp:
        return pd.Timestamp(self.s.tick_ts[max(self.k - 1, 0)]) + pd.Timedelta(
            minutes=15
        )

    def _log(self, kind: str, text: str) -> None:
        self.events.append({"time": self.now(), "type": kind, "text": text})

    def _warm_scores(self, name: str) -> np.ndarray:
        m = self.models[name]
        if m.kind == "sgd":
            return m.sgd.predict_proba(self.warm.X)[:, 1]
        return self.warm.prof_pct

    def _raw(self, r: slice, view: str) -> np.ndarray:
        s = self.s
        base = s.X_base[r]
        return np.hstack([base, profile_block(self.prof[view], s.seg[r], s.slot60[r], s.slot0[r], s.dt[r],
                                              base[:, I_RATIO])])  # fmt: skip

    def run(self, n: int) -> int:
        done = 0
        while done < n and self.step():
            done += 1
        return done

    # ------------------------------------------------------------------ main loop
    def step(self) -> bool:
        if self.done:
            return False
        s, k = self.s, self.k
        day = int(s.tick_day[k])
        if day != self.cur_day:  # new calendar day: forget a little
            self.prof["recent"].decay(self.decay ** (day - self.cur_day))
            self.cur_day = day
        self.last_batch = 0
        cutoff = s.tick_ts[k] - DELAY
        while self.n_released < k and s.tick_ts[self.n_released] <= cutoff:
            self._release(self.n_released)
            self.n_released += 1
        self._issue(k)
        self.k += 1
        if self.state == "COOLDOWN" and self.k >= self.cooldown_until:
            self.state = "MONITORING"
            self._log("STATE", "จบช่วงพัก → กลับไปเฝ้าดู")
        if self.state == "MONITORING" and self.active:
            self._open_competition()
        return True

    def _issue(self, k: int) -> None:
        s, r = self.s, self.s.rows(k)
        raw = {v: self._raw(r, v) for v in ("prior", "online", "recent")}
        X = {v: self.prep.transform(a) for v, a in raw.items()}
        for name, m in self.models.items():
            if m.kind == "sgd":
                self.scores[name][r] = m.sgd.predict_proba(X[m.view])[:, 1]
            else:
                p, _ = self.prof[m.view].lookup(s.seg[r], s.slot60[r], s.dt[r])
                self.scores[name][r] = np.where(np.isnan(p), self.prior_rate, p)
        self.pending[k] = (X["online"], X["recent"])
        # feature / prediction drift: rolling window of bin counts (no labels needed)
        fc = [bin_counts(raw["online"][:, i], sp) for i, sp in enumerate(self.specs)]
        sc = bin_counts(self.scores[self.champion][r], self.score_spec)
        if len(self.win) >= self.win_ticks:
            old_f = self.win.popleft()
            for i in range(len(fc)):
                self.win_feat[i] -= old_f[i]
        if len(self.swin) >= self.win_ticks:
            self.win_score -= self.swin.popleft()
        self.win.append(fc)
        self.swin.append(sc)
        for i in range(len(fc)):
            self.win_feat[i] += fc[i]
        self.win_score += sc
        min_ticks = int(D["min_window_days"]) * TPD
        if len(self.win) >= min_ticks:
            self.psi_now = {
                f: psi(self.ref[i], self.win_feat[i]) for i, f in enumerate(FEATURES)
            }
            self.score_psi = (
                psi(self.score_ref, self.win_score)
                if len(self.swin) >= min_ticks
                else float("nan")
            )
            top = {f: self.psi_now[f] for f in self.top}
            major = sorted(
                [f for f, v in top.items() if v >= D["psi_major"]],
                key=lambda f: -top[f],
            )
            if (
                len(major) >= D["min_major_features"]
                or max(top.values()) >= D["any_psi"]
            ):
                worst = major or [max(top, key=top.get)]
                self._alarm(
                    "feature",
                    "PSI " + ", ".join(f"{f} {top[f]:.2f}" for f in worst[:3]),
                )
            else:
                self._clear("feature")
            if np.isfinite(self.score_psi) and self.score_psi >= D["score_psi"]:
                self._alarm("prediction", f"PSI คะแนนที่ทาย {self.score_psi:.2f}")
            else:
                self._clear("prediction")
            if k % 4 == 0:
                self.drift_hist.append({"time": self.now(), "max_top_psi": max(top.values()), "n_major": len(major),
                                        "score_psi": self.score_psi, "jam_rate_7d": self._label_rate(),
                                        "ph": self.ph.stat})  # fmt: skip

    def _release(self, j: int) -> None:
        s, r = self.s, self.s.rows(j)
        y = s.y[r]
        Xo, Xr = self.pending.pop(j)
        for m in self.models.values():
            if m.learns:
                m.sgd.partial_fit(Xo if m.view == "online" else Xr, y)
        for v in ("online", "recent"):
            self.prof[v].add(s.seg[r], s.slot60[r], s.dt[r], y, s.target_ratio[r])
        self.buffer.append((Xr, y))
        self.n_labels += len(y)
        self.last_batch += len(y)
        ev = s.in_eval[r]
        ye = y[ev]
        # label drift: jam rate of the last window
        self.lab_win.append((float(ye.sum()), float(len(ye))))
        self.lab_sum += self.lab_win[-1]
        if len(self.lab_win) > self.win_ticks:
            self.lab_sum -= self.lab_win.popleft()
        if len(self.lab_win) >= int(D["min_window_days"]) * TPD:
            rate = self._label_rate()
            if abs(rate - self.label_ref) > D["label_shift"]:
                self._alarm(
                    "label", f"อัตราติด 7 วัน {rate:.3f} vs reference {self.label_ref:.3f}"
                )
            else:
                self._clear("label")
        if len(ye) >= 50 and 0 < ye.sum() < len(ye):
            sc = {
                m: v[r][ev]
                for m, v in self.scores.items()
                if np.isfinite(v[r][ev]).all()
            }
            row = {"tick": j, "time": pd.Timestamp(s.tick_ts[j]) + pd.Timedelta(minutes=60), "champion": self.champion,
                   "jam_rate": float(ye.mean()), **{f"ap_{m}": _ap(ye, v) for m, v in sc.items()}}  # fmt: skip
            x = _logloss(ye, sc[self.champion]) - _logloss(ye, sc["b2_frozen"])
            row["ph_x"] = x
            if self.ph.update(x):
                self._alarm(
                    "performance",
                    f"Page-Hinkley {self.ph.stat:.2f} > {self.ph.lam}: Champion แย่ลงต่อเนื่องเมื่อเทียบตารางเวลา",
                )
            row["ph"] = self.ph.stat
            self.history.append(row)
        if self.state == "COMPETING" and j >= self.comp["open_tick"]:
            self.comp["ticks"].append(j)
            if len(self.comp["ticks"]) >= int(C["days"]) * TPD:
                self._decide()

    # ------------------------------------------------------------------ alarms / competition
    def _alarm(self, kind: str, detail: str) -> None:
        if kind not in self.active:
            self._log("ALARM", f"{kind}: {detail}")
        self.active[kind] = detail

    def _clear(self, kind: str) -> None:
        if self.active.pop(kind, None) is not None:
            self._log("CLEAR", f"{kind} กลับสู่ปกติ")

    def _label_rate(self) -> float:
        return (
            float(self.lab_sum[0] / self.lab_sum[1])
            if self.lab_sum[1]
            else float("nan")
        )

    def _open_competition(self) -> None:
        self.n_comp += 1
        cid = f"C{self.n_comp}"
        spawned = ""
        if (
            len(self.buffer) >= TPD
        ):  # fresh challenger: refit on the last days of outcomes
            self.n_refit += 1
            name = f"refit_{self.n_refit}"
            X = np.vstack([b[0] for b in self.buffer])
            y = np.concatenate([b[1] for b in self.buffer])
            sgd = sgd_fit(
                X, y, int(M["refit_epochs"]), float(M["warm_eta0"]), self.warm.sgd
            )
            sgd.set_params(eta0=float(M["refit_online_eta0"]))
            self.models[name] = Model(
                name, "sgd", "recent", sgd, learns=True, born_tick=self.k
            )
            self.scores[name] = np.full(len(self.s.y), np.nan, np.float32)
            self.labels[name] = f"Refit #{self.n_refit} ({self.now():%d %b})"
            self.colors[name] = REFIT_COLORS[(self.n_refit - 1) % len(REFIT_COLORS)]
            spawned = f" · สร้าง {self.labels[name]} จากผลจริง {len(y):,} แถวล่าสุด"
            for old in [
                m
                for m in self.models
                if m.startswith("refit_") and m != name and m != self.champion
            ]:
                del self.models[
                    old
                ]  # keep RAM flat: at most the champion + newest refit
                del self.scores[old]
        self.comp = {
            "id": cid,
            "open_tick": self.k,
            "opened": self.now(),
            "reasons": dict(self.active),
            "ticks": [],
        }
        self.state = "COMPETING"
        self._live_cache = None
        self._log(
            "OPEN",
            f"{cid}: เปิดการแข่ง เพราะ {', '.join(self.active)}{spawned} · เก็บผลจริง {C['days']} วันแล้วตัดสิน",
        )

    def competition_table(self, ticks: list[int] | None = None) -> pd.DataFrame:
        """Every model vs the Champion on the outcomes collected so far (or the given ticks)."""
        ticks = self.comp["ticks"] if ticks is None and self.comp else (ticks or [])
        if not ticks:
            return pd.DataFrame()
        s = self.s
        idx = np.concatenate([np.arange(s.offsets[t], s.offsets[t + 1]) for t in ticks])
        idx = idx[s.in_eval[idx]]
        y, cur, day = s.y[idx].astype(bool), s.cur[idx] == 1, s.day[idx]
        champ = self.scores[self.champion][idx]
        d_ch = (
            pd.Series(champ).groupby(day).apply(lambda g: _ap(y[g.index], g.to_numpy()))
        )
        rows = []
        for name in self.models:
            sc = self.scores[name][idx]
            if not np.isfinite(sc).all():
                continue
            d = (
                pd.Series(sc)
                .groupby(day)
                .apply(lambda g: _ap(y[g.index], g.to_numpy()))
            )
            diff = (d - d_ch).dropna()
            r = {"model": name, "label": self.labels[name], "champion": name == self.champion, "pr_auc": _ap(y, sc),
                 "onset_pr_auc": _ap(y[~cur], sc[~cur]), "brier": float(np.mean((sc - y) ** 2)),
                 "days_won": int((diff > 0).sum()), "n_days": len(diff)}  # fmt: skip
            rows.append(r)
        t = pd.DataFrame(rows)
        ch = t[t["champion"]].iloc[0]
        t["delta_pr_auc"] = t["pr_auc"] - ch["pr_auc"]
        need = math.ceil(
            int(C["min_days_won"]) / int(C["days"]) * max(int(ch["n_days"]), 1)
        )
        t["gate_delta"] = t["delta_pr_auc"] >= C["min_delta_pr_auc"]
        t["gate_days"] = t["days_won"] >= need
        t["gate_onset"] = (ch["onset_pr_auc"] - t["onset_pr_auc"]) <= C[
            "max_onset_drop"
        ]
        t["gate_brier"] = (t["brier"] - ch["brier"]) <= C["max_brier_increase"]
        t.loc[
            t["champion"], ["gate_delta", "gate_days", "gate_onset", "gate_brier"]
        ] = np.nan
        return t.sort_values("pr_auc", ascending=False).reset_index(drop=True)

    def live_competition(self) -> pd.DataFrame:
        """Cached interim table for the UI (recomputed every 16 collected ticks)."""
        if self.state != "COMPETING" or not self.comp["ticks"]:
            return pd.DataFrame()
        key = len(self.comp["ticks"]) // 16
        if self._live_cache is None or self._live_cache[0] != key:
            self._live_cache = (key, self.competition_table())
        return self._live_cache[1]

    def _decide(self) -> None:
        t = self.competition_table()
        ch = t[~t["champion"]]
        best = ch.iloc[0]
        gates = ["gate_delta", "gate_days", "gate_onset", "gate_brier"]
        ok = bool(all(best[g] for g in gates))
        old = self.champion
        # every decision restarts change detection on the error stream (else a KEEP reopens at once)
        self.ph.reset()
        self._clear("performance")
        if ok:
            self.champion = best["model"]
            self.champion_since = self.k
            # the new champion is adapted to the current regime: monitor drift relative to it
            self.ref = [w / max(w.sum(), 1) for w in self.win_feat]
            idx = np.concatenate(
                [
                    np.arange(self.s.offsets[t_], self.s.offsets[t_ + 1])
                    for t_ in self.comp["ticks"]
                ]
            )
            self.score_ref = bin_counts(
                self.scores[self.champion][idx], self.score_spec
            ) / len(idx)
            self.swin.clear()
            self.win_score[:] = 0
            self.label_ref = self._label_rate()
            for kind in list(self.active):
                self._clear(kind)
            text = (
                f"{self.comp['id']}: PROMOTE {self.labels[best['model']]} แทน {self.labels[old]} "
                f"(ΔPR-AUC {best['delta_pr_auc']:+.4f}, ชนะ {best['days_won']}/{best['n_days']} วัน)"
            )
        else:
            fails = [g.removeprefix("gate_") for g in gates if not best[g]]
            text = (
                f"{self.comp['id']}: KEEP {self.labels[old]} — ตัวที่ดีสุด {self.labels[best['model']]} "
                f"ΔPR-AUC {best['delta_pr_auc']:+.4f} ไม่ผ่าน {', '.join(fails)}"
            )
        self.decisions.append({"id": self.comp["id"], "opened": self.comp["opened"], "decided": self.now(),
                               "reasons": ", ".join(self.comp["reasons"]), "decision": "PROMOTE" if ok else "KEEP",
                               "old": self.labels[old], "best": self.labels[best["model"]],
                               "delta_pr_auc": float(best["delta_pr_auc"]), "table": t})  # fmt: skip
        self._log("PROMOTE" if ok else "KEEP", text)
        self.state, self.cooldown_until, self.comp = (
            "COOLDOWN",
            self.k + int(C["cooldown_days"]) * TPD,
            None,
        )
        self._live_cache = None

    # ------------------------------------------------------------------ views
    def history_frame(self) -> pd.DataFrame:
        h = pd.DataFrame(self.history)
        if h.empty:
            return h
        cols = [c for c in h.columns if c.startswith("ap_")]
        w = int(P["evaluate"]["rolling_ticks"])
        h[cols] = h[cols].rolling(w, min_periods=8).mean()
        return h

    def psi_frame(self) -> pd.DataFrame:
        if not self.psi_now:
            return pd.DataFrame()
        t = pd.DataFrame(
            {"feature": list(self.psi_now), "psi": list(self.psi_now.values())}
        )
        t["top"] = t["feature"].isin(self.top)
        t["weight"] = t["feature"].map(self.coef0)
        return t.sort_values(["top", "psi"], ascending=[False, False]).reset_index(
            drop=True
        )
