"""Per-segment statistics + target-segment selection + snapshot coverage (all days at once).

Run after bkk_itic_daily has been backfilled for the whole period (it reads every day of
silver/itic_seg15 and silver/itic_events):

    airflow dags test bkk_segment_stats

All logic lives in src/bkk_traffic/transform/itic_15min.py (build_segment_stats).
"""

from __future__ import annotations

from datetime import datetime

from airflow.sdk import dag, task


@dag(
    dag_id="bkk_segment_stats",
    description="silver seg15 -> segment stats, target selection (D3/D4), snapshot coverage",
    schedule=None,
    start_date=datetime(2022, 6, 1),
    catchup=False,
    tags=["bkk", "silver"],
)
def bkk_segment_stats():
    @task
    def build_segment_stats() -> dict:
        from bkk_traffic.transform import itic_15min

        r = itic_15min.build_segment_stats()
        return {
            k: r[k]
            for k in (
                "n_segments",
                "n_target_segments",
                "share_train_buckets_kept",
                "n_snapshots_missing",
            )
        }

    build_segment_stats()


bkk_segment_stats()
