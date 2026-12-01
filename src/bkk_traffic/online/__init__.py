"""Online ML system: score every 15 minutes, learn from outcomes as they arrive, retrain + gate nightly.

    settings   paths and values from configs/config.yaml -> online
    store      DuckDB of the system (predictions, metrics, drift, events, current historical profile)
    data       historical profile refresh + feature rows "as known at time t"
    models     LightGBM champion / challenger in the MLflow Model Registry + SGD online learner
    monitor    daily metrics, PSI drift, triggers, Champion / Challenger gate
    service    run_tick / run_nightly / bootstrap  (called by the Airflow DAGs and by replay)
    replay     CLI that runs the whole period in one process (history replay)
    dashboard  Streamlit monitor (read-only)

Time convention: `now` = issue time. The 15-min bucket [ts, ts+15) is complete at ts+15, so a tick
at `now` scores rows with ts = now - 15 min, and learns from rows whose outcome bucket
[ts+60, ts+75) has ended: ts <= now - 75 min.
"""
