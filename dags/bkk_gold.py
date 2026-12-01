"""Gold feature table: train-only artifacts -> features + labels per day -> summary.

Run after bkk_itic_daily (all days) and bkk_segment_stats, plus the segment dimension
(`uv run python -m bkk_traffic.transform.segments`, task build_segments below):

    airflow dags test bkk_gold

All logic lives in src/bkk_traffic/features/gold.py and src/bkk_traffic/transform/segments.py.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from airflow.sdk import dag, task


@dag(
    dag_id="bkk_gold",
    description="segment dim + graph -> free-flow/history (train only) -> gold features per day",
    schedule=None,
    start_date=datetime(2022, 6, 1),
    catchup=False,
    tags=["bkk", "gold", "features"],
)
def bkk_gold():
    @task
    def build_segments() -> dict:
        from bkk_traffic.transform import segments

        r = segments.build()
        return {k: r[k] for k in ("n_segments", "n_target_segments", "graph_edges")}

    @task
    def build_artifacts(_seg: dict) -> list[str]:
        """Free-flow P90 + ratio history from the train window only; returns the days to build."""
        from bkk_traffic.config import load_config
        from bkk_traffic.features import gold

        gold.build_artifacts()
        p = load_config()["period"]
        a, b = date.fromisoformat(p["start"]), date.fromisoformat(p["end"])
        return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]

    @task(max_active_tis_per_dagrun=2)  # each day loads ~10 days of seg15 into DuckDB
    def build_day(day: str) -> dict:
        from bkk_traffic.features import gold

        r = gold.build_day(day)
        return {k: r[k] for k in ("date", "n_rows", "share_congested", "share_onset")}

    @task
    def build_summary(_days: list[dict]) -> dict:
        from bkk_traffic.features import gold

        return gold.build_summary()["splits"]

    build_summary(build_day.expand(day=build_artifacts(build_segments())))


bkk_gold()
