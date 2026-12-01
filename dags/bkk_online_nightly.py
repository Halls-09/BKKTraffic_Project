"""Online ML, nightly at 01:30: yesterday's metrics + drift, Champion / Challenger gate, profile refresh, retrain.

Waits (retries) until all 96 ticks of yesterday are in the online DB, so it is safe to backfill
it together with bkk_online_tick:

    airflow backfill create --dag-id bkk_online_nightly --from-date 2022-08-25 --to-date 2022-10-01

All logic lives in src/bkk_traffic/online/service.py (run_nightly).
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.exceptions import AirflowException
from airflow.sdk import dag, get_current_context, task


def _now() -> datetime:
    end = get_current_context()["data_interval_end"]
    return datetime(end.year, end.month, end.day, end.hour, end.minute)


@dag(
    dag_id="bkk_online_nightly",
    description="online ML nightly: metrics, PSI drift, gate (promote/reject), profile refresh, retrain",
    schedule="30 1 * * *",
    start_date=datetime(2022, 8, 25),
    end_date=datetime(2022, 10, 2),
    catchup=False,
    max_active_runs=1,
    # a retrain takes a few minutes; wait up to 2 h for yesterday's ticks to finish
    default_args={
        "retries": 12,
        "retry_delay": timedelta(minutes=10),
        "pool": "online_db",
        "execution_timeout": timedelta(minutes=45),
    },
    tags=["bkk", "online"],
)
def bkk_online_nightly():
    @task
    def nightly() -> dict:
        from bkk_traffic.online import service

        res = service.run_nightly(_now())
        if res["status"] == "incomplete":
            raise AirflowException(
                f"ticks of {res['day']} not complete yet ({res['ticks']}/96) - retry later"
            )
        res.pop("decided", None)
        return {k: str(v) for k, v in res.items()}

    nightly()


bkk_online_nightly()
