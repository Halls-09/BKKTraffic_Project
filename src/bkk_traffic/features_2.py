"""Model-ready feature matrices, built in DuckDB.

Historical-profile modes (`hist=`)
----------------------------------
"raw"  Use gold's `hist_*` columns as-is. They are averaged over ALL train days, so a
       train row's own target is inside its own feature (in-sample, mildly leaky).
"oof"  Out-of-fold by week blocks (default). Profile days are cut into 7-day blocks and
       assigned to N_FOLDS folds; a FIT row gets a profile built only from the OTHER
       folds. Within one (group, fold) the value is constant, so it cannot encode the
       row's own label. Non-fit rows (valid/test, CV-eval) get the profile from all
       profile days. Profiles are recomputed from gold's target observations.

Do NOT use leave-one-out ((sum - y) / (n - 1)): within a group it takes exactly two
values decided by y, so trees separate the label perfectly (Phase 2 run #1: 100% of
groups separable, early stopping at 4 trees). tests/test_features.py guards this.

Optional extras (Phase 2b)
--------------------------
smoothing=m   adds `hist_*_sm` columns: (sum + m * segment_prior) / (n + m), where the
              segment prior is the segment's own mean over the same (oof or full) days.
derived=True  joins the causal "today vs normal" table built by bkk_traffic.derived.

Two entry points share one SQL builder:
  load_features(split, ...)          the fixed train/valid/test split (profile = train)
  load_rows(rows_where, fit_cond, profile_where, ...)   arbitrary windows (rolling CV)
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
import polars as pl

from bkk_traffic.config_2 import CATEGORICAL, FEATURES_TABLE, NON_FEATURES, TARGET_CLS
from bkk_traffic.data import connect

HistMode = Literal["raw", "oof"]
N_FOLDS = 5
FOLD_BLOCK_DAYS = 7
MIN_HIST_OBS = (
    2  # profile cells with fewer observations become NULL (unsmoothed columns)
)
_EPOCH = "DATE '2022-06-01'"

GROUP = ["seg_id", "h", "m", "day_type"]
HIST_COLS = [
    "hist_pct_congested_t60",
    "hist_avg_ratio_t60",
    "hist_avg_speed_t60",
    "hist_pct_congested_t",
    "hist_avg_ratio_t",
    "hist_avg_speed_t",
]
SMOOTHED_COLS = [f"{c}_sm" for c in HIST_COLS]

ENGINEERED = {
    # what the profile expects to change over the next hour
    "hist_ratio_delta": "hist_avg_ratio_t60 - hist_avg_ratio_t",
    "hist_pct_delta": "hist_pct_congested_t60 - hist_pct_congested_t",
    # current state relative to what is normal at the TARGET time
    "ratio_vs_hist_t60": "ratio - hist_avg_ratio_t60",
    # profile at t+60 shifted by today's anomaly at t
    "anomaly_projected_ratio": "hist_avg_ratio_t60 + (ratio - hist_avg_ratio_t)",
    # 1-hour trend and neighbour context
    "ratio_trend_1h": "ratio - ratio_lag_60m",
    "downstream_vs_self": "downstream_avg_ratio_t - ratio",
    "district_vs_self": "district_avg_ratio_t - ratio",
}


def fold_expr(date_sql: str) -> str:
    return (
        f"((date_diff('day', {_EPOCH}, {date_sql}) // {FOLD_BLOCK_DAYS}) % {N_FOLDS})"
    )


# ----------------------------------------------------------------------------- profile SQL
def _profile_ctes(profile_where: str) -> str:
    """CTEs over profile days: `tot`/`oof` per GROUP cell, `segtot`/`segoof` per segment."""
    g = ", ".join(GROUP)
    sums = "sum(sy) AS sy, sum(sr) AS sr, sum(ss) AS ss, sum(n) AS n"
    return f"""
    obs AS (
        SELECT seg_id, target_hour AS h, target_minute AS m, day_type,
               {fold_expr("target_ts::DATE")} AS fold,
               target_congested::INT AS y, target_ratio AS r, target_speed_kmh AS s
        FROM {FEATURES_TABLE}
        WHERE {TARGET_CLS} IS NOT NULL AND ({profile_where})
    ),
    agg AS (SELECT {g}, fold, sum(y) AS sy, sum(r) AS sr, sum(s) AS ss, count(*) AS n
            FROM obs GROUP BY ALL),
    tot AS (SELECT {g}, {sums} FROM agg GROUP BY ALL),
    oof AS (
        SELECT a.seg_id, a.h, a.m, a.day_type, a.fold,
               t.sy - a.sy AS sy, t.sr - a.sr AS sr, t.ss - a.ss AS ss, t.n - a.n AS n
        FROM agg a JOIN tot t USING ({g})
    ),
    segagg AS (SELECT seg_id, fold, {sums} FROM agg GROUP BY ALL),
    segtot AS (SELECT seg_id, {sums} FROM segagg GROUP BY ALL),
    segoof AS (
        SELECT a.seg_id, a.fold, t.sy - a.sy AS sy, t.sr - a.sr AS sr, t.ss - a.ss AS ss,
               t.n - a.n AS n
        FROM segagg a JOIN segtot t USING (seg_id)
    )"""


def _lookup(alias: str, hour: str, minute: str, fold: str, fit_cond: str) -> str:
    """LEFT JOINs for one time slot: cell (tot/oof) and segment prior (segtot/segoof)."""
    on = (
        f"{{t}}.seg_id = f.seg_id AND {{t}}.h = f.{hour} AND {{t}}.m = f.{minute} "
        f"AND {{t}}.day_type = f.day_type"
    )
    fit = f"AND {{t}}.fold = {fold} AND ({fit_cond})"
    return (
        f" LEFT JOIN tot {alias}T ON {on.format(t=alias + 'T')}"
        f" LEFT JOIN oof {alias}O ON {on.format(t=alias + 'O')} {fit.format(t=alias + 'O')}"
        f" LEFT JOIN segtot {alias}PT ON {alias}PT.seg_id = f.seg_id"
        f" LEFT JOIN segoof {alias}PO ON {alias}PO.seg_id = f.seg_id {fit.format(t=alias + 'PO')}"
    )


def _cols(alias: str) -> str:
    """Fit rows use the oof tables (fallback: full table when their fold has no data)."""
    out = []
    for k in ("sy", "sr", "ss", "n"):
        out.append(f"coalesce({alias}O.{k}, {alias}T.{k}) AS _{alias}_{k}")
        out.append(f"coalesce({alias}PO.{k}, {alias}PT.{k}) AS _{alias}_p{k}")
    return ", ".join(out)


def _hist_exprs(alias: str, smoothing: float) -> dict[str, str]:
    a = f"_{alias}"
    ok = f"{a}_n >= {MIN_HIST_OBS}"
    out = {}
    for key, s in (("pct", "sy"), ("ratio", "sr"), ("speed", "ss")):
        out[key] = f"CASE WHEN {ok} THEN ({a}_{s} / {a}_n)::FLOAT END"
        if smoothing:
            prior = f"({a}_p{s} / nullif({a}_pn, 0))"
            out[key + "_sm"] = (
                f"((coalesce({a}_{s}, 0) + {smoothing} * {prior}) "
                f"/ (coalesce({a}_n, 0) + {smoothing}))::FLOAT"
            )
    return out


# ----------------------------------------------------------------------------- main builder
def _build(
    rows_where: str,
    fit_cond: str,
    profile_where: str,
    hist: HistMode,
    smoothing: float,
    derived: bool,
) -> str:
    eng = ", ".join(f"({expr})::FLOAT AS {name}" for name, expr in ENGINEERED.items())
    der_join = " LEFT JOIN dv.derived d USING (seg_id, ts)" if derived else ""
    der_cols = ", d.* EXCLUDE (seg_id, ts)" if derived else ""

    if hist == "raw":
        body = (
            f"SELECT f.*{der_cols} FROM (SELECT * FROM {FEATURES_TABLE} "
            f"WHERE {rows_where}) f{der_join}"
        )
        return f"SELECT *, {eng} FROM ({body}) ORDER BY seg_id, ts"
    if hist != "oof":
        raise ValueError(f"unknown hist mode {hist!r}")

    # t60 profile excludes the fold of the TARGET date; t profile the fold of the ts date
    joined = (
        f"SELECT f.*, {_cols('p60')}, {_cols('p0')} "
        f"FROM (SELECT * FROM {FEATURES_TABLE} WHERE {rows_where}) f"
        + _lookup(
            "p60",
            "target_hour",
            "target_minute",
            fold_expr("f.target_ts::DATE"),
            fit_cond,
        )
        + _lookup("p0", "hour", "minute", fold_expr("f.ts::DATE"), fit_cond)
    )
    h60, h0 = _hist_exprs("p60", smoothing), _hist_exprs("p0", smoothing)
    helper = [
        f"_{a}_{p}{k}"
        for a in ("p60", "p0")
        for p in ("", "p")
        for k in ("sy", "sr", "ss", "n")
    ]
    names = {
        "pct": "hist_pct_congested",
        "ratio": "hist_avg_ratio",
        "speed": "hist_avg_speed",
    }
    replace = [f"{h60[k]} AS {v}_t60" for k, v in names.items()] + [
        f"{h0[k]} AS {v}_t" for k, v in names.items()
    ]
    added = ""
    if smoothing:
        added = ", " + ", ".join(
            [f"{h60[k + '_sm']} AS {v}_t60_sm" for k, v in names.items()]
            + [f"{h0[k + '_sm']} AS {v}_t_sm" for k, v in names.items()]
        )
    replaced = (
        f"SELECT * EXCLUDE ({', '.join(helper)}) REPLACE ({', '.join(replace)}){added} "
        f"FROM ({joined})"
    )
    derived_cols = (
        "SELECT * REPLACE ((ratio - hist_avg_ratio_t)::FLOAT AS ratio_vs_hist_t, "
        "(speed_kmh - hist_avg_speed_t)::FLOAT AS speed_vs_hist_t) "
        f"FROM ({replaced})"
    )
    with_der = (
        f"SELECT f.*{der_cols} FROM ({derived_cols}) f{der_join}"
        if derived
        else derived_cols
    )
    return (
        f"WITH {_profile_ctes(profile_where)} SELECT *, {eng} FROM ({with_der}) "
        "ORDER BY seg_id, ts"
    )


def _sample(sample_frac: float | None, seed: int) -> str:
    if not sample_frac:
        return ""
    return f" AND hash(seg_id || ts::VARCHAR || '{seed}') % 1000 < {int(sample_frac * 1000)}"


def build_sql(
    split: str,
    sample_frac: float | None = None,
    hist: HistMode = "oof",
    seed: int = 42,
    labeled_only: bool = True,
    where_extra: str | None = None,
    smoothing: float = 0,
    derived: bool = False,
) -> str:
    rows = f"split = '{split}'"
    if labeled_only:
        rows += f" AND {TARGET_CLS} IS NOT NULL"
    if where_extra:
        rows += f" AND ({where_extra})"
    rows += _sample(sample_frac, seed)
    return _build(
        rows, "f.split = 'train'", "split = 'train'", hist, smoothing, derived
    )


def _run(sql: str, columns: list[str] | None, derived: bool) -> pl.DataFrame:
    if columns:
        cols = ", ".join(f'"{c}"' for c in dict.fromkeys(columns))
        sql = f"SELECT {cols} FROM ({sql}) ORDER BY seg_id, ts"
    return connect(derived=derived).sql(sql).pl()


def load_features(
    split: str,
    sample_frac: float | None = None,
    hist: HistMode = "oof",
    seed: int = 42,
    columns: list[str] | None = None,
    labeled_only: bool = True,
    where_extra: str | None = None,
    smoothing: float = 0,
    derived: bool = False,
) -> pl.DataFrame:
    """Rows of one split, sorted by (seg_id, ts) so different hist modes align.

    `columns` projects inside DuckDB, so only those columns ever reach Python memory.
    `labeled_only=False` keeps rows whose t+60 slot was never observed (real-time use).
    `where_extra` is an extra SQL predicate on gold columns, e.g. "ts = TIMESTAMP '...'".
    """
    sql = build_sql(
        split, sample_frac, hist, seed, labeled_only, where_extra, smoothing, derived
    )
    return _run(sql, columns, derived)


def load_rows(
    rows_where: str,
    fit: bool,
    profile_where: str,
    sample_frac: float | None = None,
    seed: int = 42,
    columns: list[str] | None = None,
    smoothing: float = 0,
    derived: bool = False,
) -> pl.DataFrame:
    """Labeled rows matching `rows_where`, hist profile from `profile_where` days.

    fit=True  -> rows get OUT-OF-FOLD profiles (they are training rows)
    fit=False -> rows get the full profile (they are evaluation / scoring rows)
    """
    rows = f"{TARGET_CLS} IS NOT NULL AND ({rows_where}){_sample(sample_frac, seed)}"
    sql = _build(
        rows, "TRUE" if fit else "FALSE", profile_where, "oof", smoothing, derived
    )
    return _run(sql, columns, derived)


# ----------------------------------------------------------------------------- helpers
def model_features(df: pl.DataFrame, engineered: bool = True) -> list[str]:
    cols = [c for c in df.columns if c not in NON_FEATURES]
    if not engineered:
        cols = [c for c in cols if c not in ENGINEERED]
    return cols


def category_levels() -> dict[str, list[str]]:
    """Fixed category levels from the whole table so train/valid/test codes agree."""
    con = connect()
    return {
        c: [
            r[0]
            for r in con.sql(
                f"SELECT DISTINCT {c} FROM {FEATURES_TABLE} "
                f"WHERE {c} IS NOT NULL ORDER BY 1"
            ).fetchall()
        ]
        for c in CATEGORICAL
    }


def to_pandas_X(
    df: pl.DataFrame, features: list[str], levels: dict[str, list[str]]
) -> pd.DataFrame:
    """float32 numerics + pandas Categorical with fixed levels (LightGBM-ready)."""
    num = [c for c in features if c not in levels]
    cat = [c for c in features if c in levels]
    X = df.select(pl.col(num).cast(pl.Float32), pl.col(cat).cast(pl.Utf8)).to_pandas()
    for c in cat:
        X[c] = pd.Categorical(X[c], categories=levels[c])
    return X[features]


def label_separability(
    df: pl.DataFrame, col: str = "hist_pct_congested_t60", min_rows: int = 10
) -> float:
    """Leak check: share of (seg, slot, day_type) groups with both classes in which `col`
    alone separates the label perfectly. ~0 is healthy; LOO gives 1.0."""
    g = (
        df.group_by("seg_id", "target_hour", "target_minute", "day_type")
        .agg(
            pl.col(col).filter(pl.col(TARGET_CLS)).max().alias("max_pos"),
            pl.col(col).filter(~pl.col(TARGET_CLS)).min().alias("min_neg"),
            pl.col(col).filter(pl.col(TARGET_CLS)).min().alias("min_pos"),
            pl.col(col).filter(~pl.col(TARGET_CLS)).max().alias("max_neg"),
            pl.len().alias("n"),
            pl.col(TARGET_CLS).n_unique().alias("k"),
        )
        .filter((pl.col("k") == 2) & (pl.col("n") >= min_rows))
    )
    sep = (pl.col("max_pos") < pl.col("min_neg")) | (
        pl.col("min_pos") > pl.col("max_neg")
    )
    v = g.select(sep.cast(pl.Float64).mean()).item()
    return float("nan") if v is None else v  # no qualifying groups (tiny sample)
