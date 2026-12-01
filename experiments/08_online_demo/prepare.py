"""Build the replay inputs for the online demo (run once, ~3-6 min).

    uv run python experiments/08_online_demo/prepare.py

writes experiments/08_online_demo/data/
    segments.parquet       seg_code -> seg_id, lat, lon, district, road names
    prior_profile.npz      counts per (segment, target slot, day type) over TRAIN targets only
    warm_train.parquet     train sample for the SGD warm start, profile features OUT-OF-FOLD
    stream.parquet         labeled test rows sorted by ts + base features + v1 LightGBM score
    prepare_meta.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import online as ol

from bkk_traffic.config import project_root
from bkk_traffic.features_2 import load_features

ROOT = project_root()
P = ol.P
TABLE = "gold.ml_features_15m"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    ol.DATA.mkdir(parents=True, exist_ok=True)
    db = ROOT / P["data"]["db"]
    con = duckdb.connect(str(db), read_only=True)

    # ---- segments: one code per seg_id in the whole table
    seg = con.execute(
        f"""SELECT seg_id, any_value(lat) AS lat, any_value(lon) AS lon, any_value(district) AS district,
                   any_value(inbound_outbound) AS direction
            FROM {TABLE} GROUP BY seg_id ORDER BY seg_id"""
    ).df()
    seg.insert(0, "seg_code", np.arange(len(seg), dtype=np.int32))
    names_db = ROOT / P["data"]["names_db"]
    try:
        con.execute(f"ATTACH '{names_db.as_posix()}' AS names (READ_ONLY)")
        names = con.execute("SELECT seg_id, road_name_th, road_name_en, from_place_th, to_place_th "
                            "FROM names.silver.dim_segment").df()  # fmt: skip
        seg = seg.merge(names, on="seg_id", how="left")
    except duckdb.Error as e:
        log(f"no road names ({e})")
        seg["road_name_th"] = seg["seg_id"]
    seg["road_name_th"] = seg["road_name_th"].fillna(seg["seg_id"])
    seg.to_parquet(ol.DATA / "segments.parquet", index=False)
    code = dict(zip(seg["seg_id"], seg["seg_code"], strict=True))
    log(f"segments: {len(seg):,}")

    # ---- prior profile from TRAIN targets (what is known before the test period starts)
    g = con.execute(
        f"""SELECT seg_id, target_hour AS h, target_minute AS m, day_type,
                   sum(target_congested::INT) AS sy, sum(target_ratio) AS sr, count(*) AS n
            FROM {TABLE} WHERE split = 'train' AND target_congested IS NOT NULL GROUP BY ALL"""
    ).df()
    shape = (len(seg), ol.N_SLOTS, len(ol.DAYTYPES))
    sy, sr, n = np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=np.int32)
    idx = (g["seg_id"].map(code).to_numpy(), ol.slot(g["h"], g["m"]),
           g["day_type"].map(ol.DAYTYPES).fillna(0).astype(int).to_numpy())  # fmt: skip
    sy[idx], sr[idx], n[idx] = g["sy"].to_numpy(), g["sr"].to_numpy(), g["n"].to_numpy()
    np.savez_compressed(ol.DATA / "prior_profile.npz", sy=sy, sr=sr, n=n)
    log(
        f"prior profile: {int(n.sum()):,} train targets in {int((n > 0).sum()):,} cells"
    )

    # ---- warm-start sample: out-of-fold profile (a row never sees its own label)
    hist = {"hist_pct_congested_t60": "prof_pct_t60", "hist_avg_ratio_t60": "prof_ratio_t60",
            "hist_pct_congested_t": "prof_pct_t", "hist_avg_ratio_t": "prof_ratio_t"}  # fmt: skip
    w = load_features("train", sample_frac=float(P["data"]["warm_sample_frac"]), hist="oof",
                      columns=["seg_id", "ts", "target_congested", *ol.BASE_FEATURES, *hist])  # fmt: skip
    w = (
        w.with_columns(pl.col(pl.Boolean).cast(pl.Float32))
        .to_pandas()
        .rename(columns=hist)
    )
    w["y"] = w.pop("target_congested").astype(np.int8)
    w["ratio_vs_prof_t"] = w["ratio"] - w["prof_ratio_t"]
    w.to_parquet(ol.DATA / "warm_train.parquet", index=False)
    log(f"warm-start rows: {len(w):,} (jam rate {w['y'].mean():.3f})")

    # ---- the stream: labeled test rows in time order
    feats = ", ".join(f'"{c}"::FLOAT AS "{c}"' for c in ol.BASE_FEATURES)
    s = con.execute(
        f"""SELECT seg_id, ts, target_hour, target_minute, hour, minute, day_type,
                   target_congested::TINYINT AS y, coalesce(is_congested, FALSE)::TINYINT AS cur,
                   target_ratio::FLOAT AS target_ratio, {feats}
            FROM {TABLE} WHERE split = 'test' AND target_congested IS NOT NULL
            ORDER BY ts, seg_id"""
    ).df()
    s["seg_code"] = s["seg_id"].map(code).astype(np.int32)
    s["dt"] = s.pop("day_type").map(ol.DAYTYPES).fillna(0).astype(np.int8)
    v1 = pd.read_parquet(
        ROOT / P["data"]["static_predictions"], columns=["seg_id", "ts", "p_lgbm"]
    )
    s["ts"] = s["ts"].astype("datetime64[ns]")
    v1["ts"] = v1["ts"].astype("datetime64[ns]")
    s = s.merge(
        v1.rename(columns={"p_lgbm": "p_v1"}),
        on=["seg_id", "ts"],
        how="left",
        validate="one_to_one",
    )
    matched = float(s["p_v1"].notna().mean())
    if matched < 0.999:
        raise ValueError(
            f"only {matched:.2%} of stream rows have a v1 score - check {P['data']['static_predictions']}"
        )
    s["p_v1"] = s["p_v1"].fillna(float(s["y"].mean()))
    s = (
        s.sort_values(["ts", "seg_id"], kind="stable")
        .drop(columns="seg_id")
        .reset_index(drop=True)
    )
    s.to_parquet(ol.DATA / "stream.parquet", index=False)
    log(
        f"stream: {len(s):,} rows, {s['ts'].nunique():,} ticks, v1 matched {matched:.4%}"
    )

    (ol.DATA / "prepare_meta.json").write_text(json.dumps({
        "db": P["data"]["db"], "n_segments": len(seg), "n_stream": len(s), "n_ticks": int(s["ts"].nunique()),
        "n_warm": len(w), "prior_targets": int(n.sum()), "v1_matched": matched,
        "seconds": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")  # fmt: skip
    con.close()
    log(f"done ({time.time() - t0:.0f}s) -> {ol.DATA}")


if __name__ == "__main__":
    main()
