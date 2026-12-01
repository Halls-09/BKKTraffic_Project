from bkk_traffic.config_2 import FEATURES_TABLE, HORIZON_MIN
from bkk_traffic.data import connect, feature_columns


def test_horizon_is_one_hour():
    con = connect()
    bad = con.sql(
        f"SELECT count(*) FROM {FEATURES_TABLE} "
        f"WHERE date_diff('minute', ts, target_ts) <> {HORIZON_MIN}"
    ).fetchall()[0][0]
    assert bad == 0


def test_splits_are_time_ordered():
    con = connect()
    rows = con.sql(
        f"SELECT split, min(ts), max(target_ts) FROM {FEATURES_TABLE} GROUP BY 1"
    ).fetchall()
    s = {r[0]: r[1:] for r in rows}
    assert s["train"][1] < s["valid"][0] and s["valid"][1] < s["test"][0]


def test_no_target_leakage_in_features():
    cols = feature_columns()
    assert not any(
        c.startswith("target_")
        and c
        not in {"target_hour", "target_minute", "target_hour_sin", "target_hour_cos"}
        for c in cols
    )
