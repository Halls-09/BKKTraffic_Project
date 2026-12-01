import polars as pl

from bkk_traffic.config_2 import TARGET_CLS
from bkk_traffic.cv import FINAL, FOLDS
from bkk_traffic.derived import DERIVED_FEATURES
from bkk_traffic.features_2 import SMOOTHED_COLS, label_separability, load_features

CV3 = FOLDS[2]
COLS = ["seg_id", "ts", "target_ts", "hist_pct_congested_t60", "hist_avg_ratio_t"]


def test_folds_are_ordered_and_disjoint():
    for a, b in zip(FOLDS, FOLDS[1:] + [FINAL], strict=True):
        assert a.eval_start < a.eval_end < b.eval_start


def test_cv3_equals_phase2_valid_setup():
    """CV3 eval == notebook-03 valid (same rows, same out-of-sample profile)."""
    ev = CV3.load_eval(sample_frac=0.01, columns=COLS)
    va = load_features("valid", sample_frac=0.01, hist="oof", columns=COLS)
    assert ev.equals(va)


def test_fit_rows_never_reach_eval_window():
    for f in FOLDS:
        fit = f.load_fit(0.002, columns=["seg_id", "ts", "target_ts"])
        assert fit["target_ts"].max().date() < f.eval_start


def test_smoothed_and_derived_load_without_leak():
    cols = [
        "seg_id",
        "ts",
        "target_hour",
        "target_minute",
        "day_type",
        TARGET_CLS,
        *SMOOTHED_COLS,
        *DERIVED_FEATURES["recent"],
        *DERIVED_FEATURES["anomaly"],
    ]
    fit = CV3.load_fit(0.05, columns=cols, smoothing=10, derived=True)
    assert fit.select(pl.col(SMOOTHED_COLS[0]).is_null().mean()).item() < 0.01
    assert label_separability(fit, SMOOTHED_COLS[0]) < 0.05
    # rolling features change daily, so separability is not a meaningful leak check for
    # them (current `ratio` scores the same); causality is tested by recomputation below


def test_recent_profile_is_causal_recomputation():
    """Recompute rec14_pct_t60 by hand for ~200 rows: same value, only past days used."""
    from bkk_traffic.data import connect

    g = "gold.ml_features_15m"
    con = connect(derived=True)
    con.sql(f"""CREATE TEMP TABLE s AS SELECT seg_id, ts, target_ts FROM {g}
                WHERE target_congested IS NOT NULL AND hash(seg_id || ts::VARCHAR) % 100000 = 7""")
    r = con.sql(f"""
    WITH cal AS (SELECT target_ts::DATE d,
                        CASE WHEN any_value(day_type)='workday' THEN 'W' ELSE 'O' END dc
                 FROM {g} GROUP BY 1),
    o AS (SELECT seg_id, ts, any_value(c) c FROM (
            SELECT seg_id, ts, is_congested::INT c FROM {g}
            UNION ALL SELECT seg_id, target_ts, target_congested::INT FROM {g}
            WHERE target_congested IS NOT NULL) GROUP BY ALL),
    manual AS (
        SELECT s.seg_id, s.ts, avg(o.c) pct, max(o.ts) latest
        FROM s JOIN cal ct ON ct.d = s.target_ts::DATE
        LEFT JOIN o ON o.seg_id = s.seg_id AND hour(o.ts) = hour(s.target_ts)
             AND minute(o.ts) = minute(s.target_ts)
             AND o.ts::DATE BETWEEN s.target_ts::DATE - 14 AND s.target_ts::DATE - 1
             AND (SELECT dc FROM cal WHERE cal.d = o.ts::DATE) = ct.dc
        GROUP BY ALL)
    SELECT count(*), avg((abs(coalesce(m.pct, -1) - coalesce(d.rec14_pct_t60, -1)) < 1e-5)::INT),
           bool_and(coalesce(m.latest, TIMESTAMP '2000-01-01') < s.ts)
    FROM manual m JOIN s USING (seg_id, ts) JOIN dv.derived d USING (seg_id, ts)""").fetchall()[
        0
    ]
    n, match, all_past = r
    assert n > 50 and match == 1.0 and all_past
