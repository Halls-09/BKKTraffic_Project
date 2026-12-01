"""Build the online drift-lab stream (run once, ~3-6 min). No model training here.

    uv run python experiments/09_drift_lab/prepare.py

writes experiments/09_drift_lab/data_online/
    prior_profile.npz   counts per (segment, slot, day type) of outcomes known BEFORE stream_start
    warm_train.parquet  sample of rows before stream_start, profile features OUT-OF-FOLD (warm start)
    stream.parquet      labeled rows from stream_start on, sorted by ts
    meta.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import online_lab as ol

from bkk_traffic.config import project_root
from bkk_traffic.features_2 import load_rows

ROOT = project_root()
TABLE = "gold.ml_features_15m"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    ol.DATA.mkdir(parents=True, exist_ok=True)
    start = ol.P["data"]["stream_start"]
    cut = f"TIMESTAMP '{start}'"
    con = duckdb.connect(str(ROOT / ol.P["data"]["db"]), read_only=True)
    con.execute("SET memory_limit = '2GB'")

    segs = [
        r[0]
        for r in con.execute(
            f"SELECT DISTINCT seg_id FROM {TABLE} ORDER BY 1"
        ).fetchall()
    ]
    code = {s: i for i, s in enumerate(segs)}

    # ---- prior profile: only outcomes whose target bucket ended before the stream starts
    g = con.execute(
        f"""SELECT seg_id, target_hour AS h, target_minute AS m, day_type,
                   sum(target_congested::INT) AS sy, sum(target_ratio) AS sr, count(*) AS n
            FROM {TABLE} WHERE target_congested IS NOT NULL AND target_ts < {cut} - INTERVAL 15 MINUTE
            GROUP BY ALL"""
    ).df()
    shape = (len(segs), ol.N_SLOTS, len(ol.DAYTYPES))
    sy, sr, n = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    idx = (g["seg_id"].map(code).to_numpy(), ol.slot(g["h"], g["m"]),
           g["day_type"].map(ol.DAYTYPES).fillna(0).astype(int).to_numpy())  # fmt: skip
    sy[idx], sr[idx], n[idx] = g["sy"].to_numpy(), g["sr"].to_numpy(), g["n"].to_numpy()
    np.savez_compressed(ol.DATA / "prior_profile.npz", sy=sy, sr=sr, n=n)
    log(f"prior profile: {int(n.sum()):,} outcomes before {start}")

    # ---- warm start: rows before the stream, out-of-fold profile from the same pre-stream days
    hist = {"hist_pct_congested_t60": "prof_pct_t60", "hist_avg_ratio_t60": "prof_ratio_t60",
            "hist_pct_congested_t": "prof_pct_t", "hist_avg_ratio_t": "prof_ratio_t"}  # fmt: skip
    w = load_rows(f"ts < {cut} AND target_ts < {cut}", fit=True, profile_where=f"target_ts < {cut}",
                  sample_frac=float(ol.P["data"]["warm_sample_frac"]),
                  columns=["seg_id", "ts", "target_congested", *ol.BASE, *hist])  # fmt: skip
    w = (
        w.with_columns(pl.col(pl.Boolean).cast(pl.Float32))
        .to_pandas()
        .rename(columns=hist)
    )
    w["y"] = w.pop("target_congested").astype(np.int8)
    w["ratio_vs_prof_t"] = w["ratio"] - w["prof_ratio_t"]
    w.to_parquet(ol.DATA / "warm_train.parquet", index=False)
    log(f"warm start: {len(w):,} rows (jam rate {w['y'].mean():.3f})")

    # ---- stream
    feats = ", ".join(f'"{c}"::FLOAT AS "{c}"' for c in ol.BASE)
    s = con.execute(
        f"""SELECT seg_id, ts, target_hour, target_minute, hour, minute, day_type,
                   target_congested::TINYINT AS y, coalesce(is_congested, FALSE)::TINYINT AS cur,
                   target_ratio::FLOAT AS target_ratio, {feats}
            FROM {TABLE} WHERE target_congested IS NOT NULL AND ts >= {cut}
            ORDER BY ts, seg_id"""
    ).df()
    s["seg_code"] = s.pop("seg_id").map(code).astype(np.int32)
    s["dt"] = s.pop("day_type").map(ol.DAYTYPES).fillna(0).astype(np.int8)
    s["ts"] = s["ts"].astype("datetime64[ns]")
    s.to_parquet(ol.DATA / "stream.parquet", index=False)
    log(
        f"stream: {len(s):,} rows, {s['ts'].nunique():,} ticks, {s['ts'].min()} .. {s['ts'].max()}"
    )

    (ol.DATA / "meta.json").write_text(json.dumps({
        "stream_start": start, "n_segments": len(segs), "n_stream": len(s), "n_ticks": int(s["ts"].nunique()),
        "n_warm": len(w), "prior_outcomes": int(n.sum()), "seconds": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")  # fmt: skip
    con.close()
    log(f"done ({time.time() - t0:.0f}s) -> {ol.DATA}")


if __name__ == "__main__":
    main()
