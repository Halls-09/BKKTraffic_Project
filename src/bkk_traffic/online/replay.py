"""Replay the online system over history in one process (same jobs as the Airflow DAGs, faster).

    uv run python -m bkk_traffic.online.replay                       # START .. END from config
    uv run python -m bkk_traffic.online.replay --to 2022-08-31       # a shorter run
    uv run python -m bkk_traffic.online.replay --reset               # delete the online DB, registry and state first

Order inside the loop is the same as live: every 15 minutes run_tick(now); at nightly_at run_nightly(now).
It resumes after the last tick already in the DB, so it can be stopped and restarted.
"""

from __future__ import annotations

import argparse
import shutil
import time
from datetime import datetime, timedelta

from bkk_traffic.online import data, service, store
from bkk_traffic.online import settings as S


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--to", help="last day to replay (YYYY-MM-DD), default online.end")
    ap.add_argument("--reset", action="store_true", help="start from scratch")
    args = ap.parse_args()
    # exclusive end at midnight: the last tick (now = end) scores the bucket 23:45-24:00 of the last day
    end = datetime.fromisoformat(args.to) + timedelta(days=1) if args.to else S.END
    if args.reset:
        for p in (S.DB, S.DB.with_suffix(".duckdb.wal"), S.MLFLOW_DB):
            p.unlink(missing_ok=True)
        for d in (S.STATE, S.ARTIFACTS):
            shutil.rmtree(d, ignore_errors=True)
    print(service.bootstrap(), flush=True)

    with store.connect() as con:
        last = con.execute("SELECT max(issue_time) FROM ticks").fetchone()[0]
    now = (last + S.TICK) if last else S.START + S.TICK
    hh, mm = S.nightly_time()
    cache = data.RowCache()
    t0, n = time.time(), 0
    while now <= end:
        service.run_tick(now, rows_fn=cache.get)
        n += 1
        if (now.hour, now.minute) == (hh, mm) and now.date() > S.START.date():
            res = service.run_nightly(now)
            cache.invalidate()  # the profile changed
            print(f"{now:%Y-%m-%d %H:%M} nightly: {res['status']} · champion v{res.get('champion')} "
                  f"· {', '.join(res.get('reasons') or []) or 'no drift'} · trained {res.get('trained')}", flush=True)  # fmt: skip
        if now.hour == 0 and now.minute == 0:
            print(
                f"{now:%Y-%m-%d} · {n:,} ticks · {(time.time() - t0) / 60:.1f} min",
                flush=True,
            )
        now += S.TICK
    print(
        f"done: {n:,} ticks in {(time.time() - t0) / 60:.1f} min -> {S.DB}", flush=True
    )


if __name__ == "__main__":
    main()
