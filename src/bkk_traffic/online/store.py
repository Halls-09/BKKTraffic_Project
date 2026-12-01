"""DuckDB of the online system, with the source gold table attached read-only as `src`.

DuckDB allows one writer process at a time, so every task opens a short-lived connection
(the DAGs also share the Airflow pool `online_db` of size 1) and readers retry while it is busy.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime

import duckdb

from bkk_traffic.online import settings as S

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS predictions (
        issue_time TIMESTAMP, ts TIMESTAMP, seg_id VARCHAR,
        p_champion FLOAT, v_champion VARCHAR, alert BOOLEAN, rank_champion INTEGER,
        p_challenger FLOAT, v_challenger VARCHAR, p_sgd FLOAT, p_profile FLOAT)""",
    """CREATE TABLE IF NOT EXISTS ticks (
        issue_time TIMESTAMP PRIMARY KEY, n_scored INTEGER, n_learned INTEGER,
        champion VARCHAR, challenger VARCHAR, seconds DOUBLE)""",
    """CREATE TABLE IF NOT EXISTS daily_metrics (
        day DATE, role VARCHAR, version VARCHAR, n BIGINT, jam_rate DOUBLE, pr_auc DOUBLE,
        onset_pr_auc DOUBLE, brier DOUBLE, p_at_k DOUBLE, f1 DOUBLE, onset_recall DOUBLE)""",
    """CREATE TABLE IF NOT EXISTS daily_drift (
        day DATE, version VARCHAR, feature VARCHAR, psi DOUBLE, importance DOUBLE, top BOOLEAN)""",
    "CREATE TABLE IF NOT EXISTS events (time TIMESTAMP, type VARCHAR, text VARCHAR)",
    "CREATE TABLE IF NOT EXISTS profile_meta (cutoff TIMESTAMP, n_outcomes BIGINT, refreshed_at TIMESTAMP)",
    """CREATE TABLE IF NOT EXISTS profile (
        seg_id VARCHAR, h TINYINT, m TINYINT, day_type VARCHAR, sy DOUBLE, sr DOUBLE, ss DOUBLE, n BIGINT)""",
]


@contextmanager
def connect(
    read_only: bool = False, retries: int = 60, wait: float = 2.0
) -> Iterator[duckdb.DuckDBPyConnection]:
    S.ensure_dirs()
    if read_only and not S.DB.exists():
        raise FileNotFoundError(f"{S.DB} ยังไม่มี — รัน bootstrap ก่อน")
    for attempt in range(retries):
        try:
            con = duckdb.connect(str(S.DB), read_only=read_only)
            break
        except duckdb.IOException:  # another process holds the write lock
            if attempt == retries - 1:
                raise
            time.sleep(wait)
    try:
        try:  # keeps Airflow task logs clean
            con.execute("SET enable_progress_bar = false")
        except duckdb.Error:
            pass
        con.execute(f"SET threads = {int(S.CFG['duckdb']['threads'])}")
        con.execute(f"SET memory_limit = '{S.CFG['duckdb']['memory_limit']}'")
        if not read_only:
            for ddl in SCHEMA:
                con.execute(ddl)
        con.execute(f"ATTACH '{S.SOURCE_DB.as_posix()}' AS src (READ_ONLY)")
        yield con
    finally:
        con.close()


def log_event(
    con: duckdb.DuckDBPyConnection, at: datetime, kind: str, text: str
) -> None:
    con.execute("INSERT INTO events VALUES (?, ?, ?)", [at, kind, text])
    print(f"[{at:%Y-%m-%d %H:%M}] {kind}: {text}", flush=True)
