"""Online ML, every 15 minutes: learn from outcomes that just arrived, then score the bucket that just ended.

"now" = the run's data_interval_end (= the issue time). History is replayed with a backfill:

    airflow pools set online_db 1 "online DuckDB: one writer at a time"
    airflow dags trigger bkk_online_bootstrap           # once
    airflow backfill create --dag-id bkk_online_tick --from-date 2022-08-24 --to-date 2022-09-30

For a fast history replay without Airflow use `uv run python -m bkk_traffic.online.replay`.
All logic lives in src/bkk_traffic/online/service.py.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import dag, get_current_context, task


def _now() -> datetime:
    end = get_current_context()["data_interval_end"]
    # the data is Bangkok wall-clock time without a zone: use the run's clock numbers as they are
    return datetime(end.year, end.month, end.day, end.hour, end.minute)


@dag(
    dag_id="bkk_online_tick",
    description="online ML tick: learn (SGD partial_fit) + score champion / challenger / SGD / profile",
    schedule="*/15 * * * *",
    start_date=datetime(2022, 8, 24),
    end_date=datetime(2022, 10, 1),
    catchup=False,  # replay with `airflow backfill create`
    max_active_runs=1,  # ticks must run in time order (the SGD learns sequentially)
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
        "pool": "online_db",
    },
    tags=["bkk", "online"],
)
def bkk_online_tick():
    @task
    def tick() -> dict:
        from bkk_traffic.online import service

        res = service.run_tick(_now())
        return {k: str(v) for k, v in res.items() if k != "sgd"}

    tick()


bkk_online_tick()
