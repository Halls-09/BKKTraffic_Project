"""Helpers shared by every ingest module (iTIC, reference tables, ...)."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import duckdb

from bkk_traffic.config import load_config, project_root


class SchemaError(ValueError):
    """Raised when a raw file does not have the expected header or types."""


class RawFileChangedError(RuntimeError):
    """Raised when a raw file's checksum differs from the one recorded at first ingest."""


def rel(p: Path) -> str:
    """Path relative to the project root, with forward slashes (same on Windows and in Docker)."""
    return p.relative_to(project_root()).as_posix()


def plain(v):
    """numpy / pandas scalars -> plain Python (int, float, ISO string) so Airflow XCom can serialize them."""
    if hasattr(v, "isoformat"):
        return v.isoformat(sep=" ") if isinstance(v, datetime) else v.isoformat()
    return v.item() if hasattr(v, "item") else v


def write_json(target: Path, payload: dict) -> None:
    """Atomic JSON write: write to .tmp then rename, so a crash never leaves a half-written file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    os.replace(tmp, target)


def connect() -> duckdb.DuckDBPyConnection:
    """DuckDB connection with the memory / thread limits from config (safe inside Docker)."""
    cfg = load_config()["duckdb"]
    tmp_dir = project_root() / "data" / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{cfg['memory_limit']}'")
    con.execute(f"SET threads = {int(cfg['threads'])}")
    con.execute(f"SET temp_directory = '{tmp_dir.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def sha256(file: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(file, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
