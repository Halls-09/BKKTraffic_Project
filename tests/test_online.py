"""Leakage guards of the online system, on a tiny in-memory copy of the gold schema (no real data)."""

from __future__ import annotations

from datetime import datetime, timedelta

import duckdb
import polars as pl
import pytest

from bkk_traffic.online import data, service, store
from bkk_traffic.online import settings as S

T0 = datetime(2022, 9, 1, 8, 0)


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute("ATTACH ':memory:' AS src")
    c.execute("CREATE SCHEMA src.gold")
    c.execute("""CREATE TABLE src.gold.ml_features_15m (seg_id VARCHAR, ts TIMESTAMP, target_ts TIMESTAMP,
                 hour TINYINT, minute TINYINT, target_hour TINYINT, target_minute TINYINT, day_type VARCHAR,
                 ratio FLOAT, speed_kmh FLOAT, target_congested BOOLEAN, target_ratio FLOAT, target_speed_kmh FLOAT,
                 hist_pct_congested_t60 FLOAT, hist_avg_ratio_t60 FLOAT, hist_avg_speed_t60 FLOAT,
                 hist_pct_congested_t FLOAT, hist_avg_ratio_t FLOAT, hist_avg_speed_t FLOAT,
                 ratio_vs_hist_t FLOAT, speed_vs_hist_t FLOAT)""")  # fmt: skip
    for ddl in store.SCHEMA:
        c.execute(ddl)
    # segment A: the same target slot (09:00) on 3 days; the newest outcome ends after the cutoff
    for d, y in ((-2, True), (-1, False), (0, True)):
        ts = T0 + timedelta(days=d)
        tt = ts + timedelta(hours=1)
        c.execute("INSERT INTO src.gold.ml_features_15m VALUES ('A', ?, ?, 8, 0, 9, 0, 'workday', 0.4, 20, ?, 0.3, 15,"
                  " 0.99, 0.99, 99, 0.99, 0.99, 99, 0.0, 0.0)", [ts, tt, y])  # fmt: skip
    yield c
    c.close()


def test_profile_only_uses_outcomes_known_at_cutoff(con):
    # outcome of T0's row is the bucket [09:00, 09:15) of day 0: unknown at 09:10, known at 09:15
    data.refresh_profile(con, T0 + timedelta(hours=1, minutes=10))
    assert con.execute("SELECT n, sy FROM profile").fetchone() == (2, 1.0)
    data.refresh_profile(con, T0 + timedelta(hours=1, minutes=15))
    assert con.execute("SELECT n, sy FROM profile").fetchone() == (3, 2.0)


def test_rows_replace_gold_history_with_online_profile(con):
    data.refresh_profile(con, T0 + timedelta(hours=1, minutes=10))
    r = data.rows(con, T0, T0 + S.TICK)
    assert r.height == 1
    assert r["hist_pct_congested_t60"][0] == pytest.approx(
        0.5
    )  # 1 jam of 2 known outcomes, not gold's 0.99
    assert r["hist_pct_congested_t"][0] is None  # no outcome for slot 08:00 yet (n < 2)


class _FakeSGD:
    def __init__(self, last):
        self.last_learned, self.seen = last, []

    def learn(self, rows, at):
        self.seen.append((rows["ts"].min(), rows["ts"].max()))
        return rows.height


def test_learning_never_uses_an_outcome_from_the_future():
    now = datetime(2022, 9, 1, 10, 0)
    calls = []

    def rows_fn(_con, a, b):
        calls.append((a, b))
        ts = pl.datetime_range(a, b - S.TICK, interval="15m", eager=True)
        return pl.DataFrame({"ts": ts, "target_congested": [True] * len(ts)})

    sgd = _FakeSGD(last=now - S.LEARN_LAG - 4 * S.TICK)
    service._learn(None, sgd, now, rows_fn)
    a, b = calls[-1]
    assert (
        b - S.TICK == now - S.LEARN_LAG
    )  # newest learned row: its outcome ended exactly at `now`
    assert (
        a == now - S.LEARN_LAG - 3 * S.TICK
    )  # resumes right after the last learned row
    assert sgd.last_learned == now - S.LEARN_LAG
    assert service._learn(None, sgd, now, rows_fn) == 0  # nothing new at the same `now`
