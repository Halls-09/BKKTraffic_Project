"""Read the gold feature table for modelling without loading all 32.8M rows into memory.

    load_split("train", cols, sample_rows=500_000)   deterministic hash sample of one split
    iter_days("val", cols)                           one DataFrame per issue date (streaming)

Sampling is a hash of (segment, ts, seed), so it gives the same rows on every machine and every
DuckDB thread count (DuckDB's own SAMPLE is only repeatable single-threaded).
"""

from __future__ import annotations

from collections.abc import Iterator

import duckdb
import numpy as np
import pandas as pd

from bkk_traffic.config import load_config, path, project_root
from bkk_traffic.features.gold import FEATURE_GROUPS

FEATURES: list[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]
CATEGORICAL: list[str] = ["road_class", "from_point_type", "to_point_type"]
LABELS: list[str] = ["y_ratio", "y_congested", "is_onset"]
# kept next to predictions for slicing the metrics (never model inputs)
EVAL_META: list[str] = ["from_loc", "to_loc", "from_dir", "ts", "target_ts", "split"]


def features_for(
    groups: list[str] | None = None, drop_groups: list[str] | None = None
) -> list[str]:
    """Feature names for the selected groups (default: all), minus dropped groups (ablation)."""
    groups = groups or list(FEATURE_GROUPS)
    drop = set(drop_groups or [])
    unknown = (set(groups) | drop) - set(FEATURE_GROUPS)
    if unknown:
        raise KeyError(
            f"ไม่รู้จักกลุ่ม feature {sorted(unknown)} (มี: {list(FEATURE_GROUPS)})"
        )
    keep = [g for g in groups if g not in drop]
    return [c for g in keep for c in FEATURE_GROUPS[g]]


def _connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads = 4")
    con.execute("SET memory_limit = '2GB'")
    tmp = project_root() / "data" / ".duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    return con


def _gold_glob() -> str:
    root = path("gold") / "itic_features"
    if not any(root.glob("date=*/part.parquet")):
        raise FileNotFoundError("ไม่พบ data/gold/itic_features (รัน features.gold ก่อน)")
    return f"read_parquet('{root.as_posix()}/date=*/part.parquet', hive_partitioning = false)"


def _select(cols: list[str]) -> str:
    return ", ".join(
        f'"{c}"' for c in dict.fromkeys(cols)
    )  # keep order, drop duplicates


def _to_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Compact dtypes: float32 numbers, bool -> float32 (NaN kept), category for strings."""
    for c in df.columns:
        s = df[c]
        if c in CATEGORICAL or c in ("from_dir", "split"):
            df[c] = s.astype("category")
        elif c in ("from_loc", "to_loc") or pd.api.types.is_datetime64_any_dtype(s):
            continue
        elif pd.api.types.is_bool_dtype(s) or s.dtype == object:
            # bool columns with NULLs (e.g. is_onset) arrive as object: True/False/None
            df[c] = s.map({True: 1.0, False: 0.0}).astype(np.float32)
        elif pd.api.types.is_numeric_dtype(s):
            df[c] = s.astype(np.float32)
    return df


def count_rows(split: str, where: str = "TRUE") -> int:
    con = _connect()
    n = con.execute(
        f"SELECT count(*) FROM {_gold_glob()} WHERE split = '{split}' AND {where}"
    ).fetchone()[0]
    con.close()
    return int(n)


def load_split(
    split: str,
    cols: list[str],
    sample_rows: int | None = None,
    where: str = "TRUE",
    seed: int | None = None,
) -> pd.DataFrame:
    """All rows of a split (or a deterministic sample of about `sample_rows`)."""
    seed = load_config()["project"]["seed"] if seed is None else seed
    cond = f"split = '{split}' AND {where}"
    if sample_rows:
        n = count_rows(split, where)
        if sample_rows < n:
            frac = sample_rows / n
            cond += (
                f" AND (hash(from_loc, to_loc, from_dir, ts, {int(seed)}) % 1000000) "
                f"< {int(frac * 1_000_000)}"
            )
    con = _connect()
    df = con.execute(f"SELECT {_select(cols)} FROM {_gold_glob()} WHERE {cond}").df()
    con.close()
    return _to_frame(df)


def iter_days(
    split: str, cols: list[str], max_days: int | None = None
) -> Iterator[pd.DataFrame]:
    """Stream a split one issue-date partition at a time (keeps memory flat)."""
    con = _connect()
    files = sorted((path("gold") / "itic_features").glob("date=*/part.parquet"))
    done = 0
    for f in files:
        df = con.execute(
            f"SELECT {_select(cols)} FROM read_parquet('{f.as_posix()}') WHERE split = '{split}'"
        ).df()
        if df.empty:
            continue
        yield _to_frame(df)
        done += 1
        if max_days and done >= max_days:
            break
    con.close()
