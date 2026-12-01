"""Online ML, once: first champion in the MLflow registry, SGD warm start, first historical profile.

    airflow dags trigger bkk_online_bootstrap

Idempotent: does nothing if a champion already exists. All logic: bkk_traffic.online.service.bootstrap.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import dag, task


@dag(
    dag_id="bkk_online_bootstrap",
    description="online ML bootstrap: train + register the first champion, warm-start the SGD learner",
    schedule=None,
    start_date=datetime(2022, 8, 24),
    catchup=False,
    default_args={
        "retries": 0,
        "pool": "online_db",
        "execution_timeout": timedelta(minutes=45),
    },
    tags=["bkk", "online"],
)
def bkk_online_bootstrap():
    @task
    def bootstrap() -> str:
        from bkk_traffic.online import service

        return service.bootstrap()

    bootstrap()


bkk_online_bootstrap()
