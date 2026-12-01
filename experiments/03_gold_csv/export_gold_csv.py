"""Export the gold feature table (data/gold/itic_features) to CSV.

Default: one gzip-compressed CSV per split -> data/export/gold_csv/{train,val,test}.csv.gz
(~4.8 GB total; uncompressed it would be ~24 GB). pandas reads .csv.gz directly:
    pd.read_csv("data/export/gold_csv/val.csv.gz")

Usage (from the project root):
    uv run python experiments/03_gold_csv/export_gold_csv.py                  # per split, gzip
    uv run python experiments/03_gold_csv/export_gold_csv.py --by all         # one file
    uv run python experiments/03_gold_csv/export_gold_csv.py --by day         # one file per issue date
    uv run python experiments/03_gold_csv/export_gold_csv.py --columns model  # features + labels + keys only
    uv run python experiments/03_gold_csv/export_gold_csv.py --split val      # only one split
    uv run python experiments/03_gold_csv/export_gold_csv.py --no-compress    # plain .csv (checks disk first)

Also writes, next to the CSVs:
    columns.csv     every exported column with its role (feature group / label / meta) and type
    manifest.json   rows per file, source, options, checksums of nothing (CSV is a derived copy)
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from bkk_traffic.config import path, project_root
from bkk_traffic.features.gold import FEATURE_GROUPS, LABELS, META

SPLITS = ["train", "val", "test"]
KEYS = ["from_loc", "to_loc", "from_dir", "ts", "issue_time", "target_ts", "split"]
SAFETY_GB = 2.0  # always leave this much disk free


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--by", choices=["split", "all", "day"], default="split")
    p.add_argument(
        "--split",
        choices=SPLITS,
        action="append",
        help="export only these splits (repeatable)",
    )
    p.add_argument("--columns", choices=["all", "model"], default="all")
    p.add_argument("--no-compress", action="store_true")
    p.add_argument(
        "--out", type=Path, default=None, help="default: data/export/gold_csv"
    )
    return p.parse_args()


def column_roles(cols: list[str]) -> list[dict]:
    group_of = {c: g for g, cs in FEATURE_GROUPS.items() for c in cs}
    roles = []
    for c in cols:
        if c in group_of:
            roles.append({"column": c, "role": "feature", "group": group_of[c]})
        elif c in LABELS:
            roles.append({"column": c, "role": "label", "group": ""})
        else:
            roles.append(
                {
                    "column": c,
                    "role": "meta (do not use as feature)" if c in META else "meta",
                    "group": "",
                }
            )
    return roles


def main() -> None:
    a = parse_args()
    src_glob = (path("gold") / "itic_features").as_posix() + "/date=*/part.parquet"
    if not list((path("gold") / "itic_features").glob("date=*/part.parquet")):
        raise SystemExit("ไม่พบ data/gold/itic_features (รัน features.gold ก่อน)")
    out_dir = a.out or project_root() / "data" / "export" / "gold_csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = a.split or SPLITS
    ext = ".csv" if a.no_compress else ".csv.gz"
    opts = "HEADER" if a.no_compress else "HEADER, COMPRESSION gzip"

    con = duckdb.connect()
    con.execute("SET threads = 4")
    con.execute("SET memory_limit = '3GB'")
    # spill (if any) goes under data/ (gitignored), not the current directory
    tmp_dir = project_root() / "data" / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory = '{tmp_dir.as_posix()}'")
    # No ORDER BY when writing: each gold partition is already sorted by (ts, segment) and the
    # glob is read in file-name (= date) order, so keeping insertion order keeps rows sorted.
    # A global ORDER BY over 22M wide rows spills ~15 GB to disk.
    con.execute("SET preserve_insertion_order = true")
    src = f"read_parquet('{src_glob}', hive_partitioning = false)"
    all_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
    types = dict(
        con.execute(
            f"SELECT column_name, column_type FROM (DESCRIBE SELECT * FROM {src})"
        ).fetchall()
    )
    if a.columns == "model":
        feats = [c for cs in FEATURE_GROUPS.values() for c in cs]
        cols = KEYS + LABELS + feats
    else:
        cols = all_cols
    select = ", ".join(f'"{c}"' for c in cols)
    where = "split IN (" + ", ".join(f"'{s}'" for s in splits) + ")"

    # ---- disk check: measure bytes/row on one day, extrapolate
    n_total = con.execute(f"SELECT count(*) FROM {src} WHERE {where}").fetchone()[0]
    probe_day = sorted((path("gold") / "itic_features").glob("date=*/part.parquet"))[14]
    probe = out_dir / f"_probe{ext}"
    n_probe = con.execute(
        f"COPY (SELECT {select} FROM read_parquet('{probe_day.as_posix()}')) TO '{probe.as_posix()}' ({opts})"
    ).fetchone()[0]
    est_gb = probe.stat().st_size / n_probe * n_total / 1e9
    probe.unlink()
    free_gb = shutil.disk_usage(out_dir).free / 1e9
    print(
        f"จะเขียน {n_total:,} แถว × {len(cols)} คอลัมน์  ขนาดประมาณ {est_gb:.1f} GB  (ดิสก์ว่าง {free_gb:.1f} GB)"
    )
    if est_gb > free_gb - SAFETY_GB:
        raise SystemExit(
            f"ดิสก์ไม่พอ: ต้องใช้ ~{est_gb:.1f} GB แต่ว่าง {free_gb:.1f} GB (เผื่อไว้ {SAFETY_GB} GB) "
            "ลองใช้ --columns model, --split หรือเอา --no-compress ออก"
        )

    # ---- what to write
    # (name, source, condition)
    if a.by == "split":
        jobs = [(s, src, f"split = '{s}'") for s in splits]
    elif a.by == "all":
        jobs = [("gold_all", src, where)]
    else:  # one partition file per day: read it directly instead of scanning the whole glob
        jobs = [
            (f.parent.name, f"read_parquet('{f.as_posix()}')", where)
            for f in sorted(
                (path("gold") / "itic_features").glob("date=*/part.parquet")
            )
        ]

    files = []
    t_all = time.time()
    for name, source, cond in jobs:
        t = time.time()
        target = out_dir / f"{name}{ext}"
        tmp = out_dir / f"{name}{ext}.tmp"
        n = con.execute(f"""
            COPY (SELECT {select} FROM {source} WHERE {cond})
            TO '{tmp.as_posix()}' ({opts})
        """).fetchone()[0]
        if n == 0:  # e.g. --by day --split val: days outside the split
            tmp.unlink(missing_ok=True)
            continue
        tmp.replace(target)
        files.append({"file": target.name, "rows": n, "bytes": target.stat().st_size})
        if a.by != "day" or len(files) % 10 == 0 or len(files) == len(jobs):
            print(
                f"  {target.name:<24} {n:>12,} แถว  {target.stat().st_size / 1e9:6.2f} GB  {time.time() - t:5.0f} s"
            )

    written = sum(f["rows"] for f in files)
    if written != n_total:
        raise SystemExit(f"จำนวนแถวไม่ตรง: เขียน {written:,} แต่ gold มี {n_total:,}")

    roles = column_roles(cols)
    with open(out_dir / "columns.csv", "w", encoding="utf-8-sig", newline="") as f:
        f.write("column,type,role,group\n")
        f.writelines(
            f"{r['column']},{types[r['column']]},{r['role']},{r['group']}\n"
            for r in roles
        )
    manifest = {
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "data/gold/itic_features (Parquet)",
        "options": {
            "by": a.by,
            "splits": splits,
            "columns": a.columns,
            "compressed": not a.no_compress,
        },
        "n_rows": written,
        "n_columns": len(cols),
        "files": files,
        "notes": [
            "CSV เป็นสำเนาเพื่อความสะดวก แหล่งข้อมูลหลักยังเป็น Parquet ใน data/gold",
            "ค่าว่าง (NULL) ใน CSV เป็นช่องว่าง; pandas อ่านเป็น NaN",
            "role = meta (do not use as feature) ห้ามใส่เป็น input ของโมเดล",
        ],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    total_gb = sum(f["bytes"] for f in files) / 1e9
    print(
        f"เสร็จ: {written:,} แถว {len(files)} ไฟล์ {total_gb:.2f} GB ใน {time.time() - t_all:.0f} s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
