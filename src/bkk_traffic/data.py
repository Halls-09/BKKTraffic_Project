"""Read-only access to the gold DuckDB tables."""

from __future__ import annotations

import duckdb
import polars as pl

from bkk_traffic.config_2 import (
    CATEGORICAL,
    DB_PATH,
    DERIVED_DB_PATH,
    FEATURES_TABLE,
    NON_FEATURES,
    TARGET_CLS,
)


def connect(read_only: bool = True, derived: bool = False) -> duckdb.DuckDBPyConnection:
    """Gold DB (read-only). derived=True also attaches the Phase-2b table as `dv`."""
    con = duckdb.connect(str(DB_PATH), read_only=read_only)
    try:  # in Jupyter, DuckDB may refuse to touch this setting without ipywidgets
        con.sql("SET enable_progress_bar = false")
    except duckdb.Error:
        pass
    if derived:
        if not DERIVED_DB_PATH.exists():
            raise FileNotFoundError(
                f"{DERIVED_DB_PATH} missing - run bkk_traffic.derived.build()"
            )
        con.sql(f"ATTACH '{DERIVED_DB_PATH.as_posix()}' AS dv (READ_ONLY)")
    return con


def feature_columns(con: duckdb.DuckDBPyConnection | None = None) -> list[str]:
    con = con or connect()
    cols = [r[0] for r in con.sql(f"DESCRIBE {FEATURES_TABLE}").fetchall()]
    return [c for c in cols if c not in NON_FEATURES]


def load_split(
    split: str,
    columns: list[str] | None = None,
    sample_frac: float | None = None,
    seed: int = 42,
    labeled_only: bool = True,
) -> pl.DataFrame:
    """Load one split ('train' | 'valid' | 'test') as a polars DataFrame.

    labeled_only drops the ~27% of rows whose target slot was never observed.
    sample_frac keeps a reproducible hash-based fraction of rows for fast iteration.
    """
    con = connect()
    cols = ", ".join(f'"{c}"' for c in columns) if columns else "*"
    sql = f"SELECT {cols} FROM {FEATURES_TABLE} WHERE split = ?"
    if labeled_only:
        sql += f" AND {TARGET_CLS} IS NOT NULL"
    if sample_frac:
        sql += f" AND hash(seg_id || ts::VARCHAR || '{seed}') % 1000 < {int(sample_frac * 1000)}"
    df = con.sql(sql, params=[split]).pl()
    for c in CATEGORICAL:
        if c in df.columns:
            df = df.with_columns(pl.col(c).cast(pl.Categorical))
    return df
