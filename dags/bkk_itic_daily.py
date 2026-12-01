"""Daily iTIC pipeline: raw CSV -> checksum manifest -> bronze Parquet -> validate -> silver events.

One DAG run = one calendar day (the run's logical date). The data is historical, so the DAG is
not scheduled forward; fill all 122 days with a backfill:

    airflow backfill create --dag-id bkk_itic_daily --from-date 2022-06-01 --to-date 2022-09-30

All logic lives in src/bkk_traffic/ingest/itic.py and src/bkk_traffic/validate/itic.py;
this file only wires the tasks together.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.exceptions import AirflowSkipException
from airflow.sdk import dag, get_current_context, task


def _run_day() -> str:
    ctx = get_current_context()
    if not ctx.get("logical_date"):
        raise ValueError(
            "รันแบบ manual ต้องระบุ logical date เช่น `airflow dags test bkk_itic_daily 2022-06-01`"
        )
    return ctx["logical_date"].strftime("%Y-%m-%d")


@dag(
    dag_id="bkk_itic_daily",
    description="iTIC raw CSV -> manifest -> bronze -> validate -> silver events (1 run = 1 day)",
    schedule="@daily",
    start_date=datetime(2022, 6, 1),
    end_date=datetime(2022, 9, 30),
    catchup=False,  # fill history with `airflow backfill create`, not catchup
    max_active_runs=2,  # each run holds ~1 day in DuckDB; keep memory in check
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    tags=["bkk", "ingest", "bronze"],
)
def bkk_itic_daily():
    @task
    def register_raw() -> dict:
        """Find the raw file, check its header, record its SHA-256 in the manifest."""
        from bkk_traffic.ingest import itic

        day = _run_day()
        try:
            return itic.register_raw(day)
        except FileNotFoundError as e:
            raise AirflowSkipException(str(e)) from e

    @task
    def to_bronze(manifest: dict) -> dict:
        """Write typed bronze Parquet for the day and save a row-level profile."""
        from bkk_traffic.ingest import itic

        return itic.to_bronze(manifest["date"], manifest)

    @task
    def log_profile(profile: dict) -> str:
        """Print the headline numbers in the task log (full profile is in data/bronze/_profile/)."""
        keys = [
            "n_rows",
            "n_snapshots",
            "n_segments",
            "n_exact_dup",
            "n_speed_out_of_range",
            "n_bad_quantity",
        ]
        print({k: profile[k] for k in keys})
        return profile["date"]

    @task
    def validate(day: str) -> dict:
        """Row rules -> clean events (silver) + quarantine; partition gates stop the run.

        Needs the districts reference table: run DAG bkk_reference once before the backfill.
        """
        from bkk_traffic.validate import itic as v

        r = v.validate_day(day)  # raises ValidationError when a gate fails
        return {
            "date": r["date"],
            "n_clean": r["n_clean"],
            "n_quarantined": r["n_quarantined"],
            "broken_rules": {k: n for k, n in r["rule_counts"].items() if n},
            "n_missing_snapshots": len(r["warnings"]["missing_snapshots"]),
        }

    # depends_on_past: the 00:00 bucket is compared with 23:45 of the previous day, so the
    # previous day must be validated first or flag_jump would depend on backfill order
    @task(depends_on_past=True)
    def build_seg15(validated: dict) -> dict:
        """Clean events -> segment x 15-min buckets (overlap-weighted) -> silver/itic_seg15."""
        from bkk_traffic.transform import itic_15min

        r = itic_15min.build_day(
            validated["date"]
        )  # raises TransformError on contract failure
        return {k: r[k] for k in ("n_rows", "n_segments", "n_buckets", "n_flag_jump")}

    build_seg15(validate(log_profile(to_bronze(register_raw()))))


bkk_itic_daily()
