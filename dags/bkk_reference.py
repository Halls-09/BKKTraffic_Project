"""Ingest reference tables (Location Table, districts, weather, holidays, calendar) -> bronze,
then check join coverage against the iTIC bronze layer.

Reference data is static for this project, so the DAG has no schedule; trigger it manually
(after bkk_itic_daily has been backfilled, because the coverage check reads iTIC bronze):

    airflow dags test bkk_reference
    # or: airflow dags trigger bkk_reference

All logic lives in src/bkk_traffic/ingest/reference.py; this file only wires the tasks together.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.sdk import dag, task


@dag(
    dag_id="bkk_reference",
    description="reference CSVs -> checksum manifest -> bronze Parquet -> join coverage check",
    schedule=None,
    start_date=datetime(2022, 6, 1),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    tags=["bkk", "ingest", "bronze", "reference"],
)
def bkk_reference():
    @task
    def list_sources() -> list[str]:
        from bkk_traffic.ingest import reference

        return list(reference.SOURCES)

    @task(max_active_tis_per_dagrun=2)  # small files, but keep DuckDB memory in check
    def ingest(name: str) -> dict:
        """register_raw (header + SHA-256) -> typed bronze Parquet + profile, for one source."""
        from bkk_traffic.ingest import reference

        p = reference.ingest(name)
        return {k: p[k] for k in ("source", "n_rows", "n_columns", "all_null_columns")}

    @task
    def check_coverage(_profiles: list[dict]) -> dict:
        """Proposal 4.2 join coverage: loc codes, districts, weather hours, calendar days."""
        from bkk_traffic.ingest import reference

        report = reference.check_coverage()  # raises CoverageError -> task fails
        lc = report["checks"]["loc_has_coordinates"]
        return {
            "pass": report["pass"],
            "locs_with_coords": f"{lc['with_coordinates']}/{lc['n_locs']}",
            "unmatched_locs": len(lc["unmatched_locs"]),
        }

    check_coverage(ingest.expand(name=list_sources()))


bkk_reference()
